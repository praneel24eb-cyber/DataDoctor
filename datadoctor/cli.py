from pathlib import Path
from typing import Literal, Optional
import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="DataDoctor: Multi-View Label-Error Detection & Hygiene CLI")
console = Console()


@app.command()
def info():
    """Prints DataDoctor library information and environment status."""
    console.print("[bold green]DataDoctor[/bold green] v2.1.0")
    console.print("Agent-Ready Multi-View Label-Error Detection, Hygiene & Disagreement-Routed Repair")


@app.command()
def audit(
    dataset: str = typer.Argument("ag_news", help="Dataset name ('ag_news', 'cifar10') or path to CSV"),
    subsample: Optional[int] = typer.Option(500, help="Subsample train size for fast audit"),
    output: str = typer.Option("scores.parquet", help="Path to export scores dataframe"),
    mode: Literal["benchmark", "real-use"] = typer.Option(
        "real-use", help="benchmark exposes latent labels for evaluation; real-use never exports them."
    ),
    run_judge: bool = typer.Option(False, help="Run capped text LLM review after routing."),
    llm_provider: Literal["mock", "groq", "gemini"] = typer.Option("mock", help="LLM provider."),
    prompt_mode: Literal["blind", "anchored"] = typer.Option("blind", help="Blind is the benchmark default."),
    degraded_reference_policy: Literal["noref", "human_queue"] = typer.Option(
        "noref", help="Fallback policy when any class lacks a trusted medoid."
    ),
    text_col: str = typer.Option("text", help="Text column for custom CSV input."),
    label_col: str = typer.Option("label", help="Observed-label column for custom CSV input."),
    split_col: Optional[str] = typer.Option(None, help="Optional train/test split column."),
    true_label_col: Optional[str] = typer.Option(None, help="Optional clean-label column."),
):
    """Run a text audit with explicit benchmark/real-use data-leakage guardrails."""
    console.print(f"[bold blue]Starting {mode} audit for {dataset}...[/bold blue]")
    from datadoctor.io.loaders import load_ag_news, load_from_csv
    from datadoctor.extractors.text import extract_text_embeddings
    from datadoctor.detectors.oof_probe import compute_oof_probabilities
    from datadoctor.detectors.v1_self_conf import compute_v1_scores
    from datadoctor.detectors.v2_knn import compute_v2_scores
    from datadoctor.detectors.v3_cross_probe import compute_v3_scores
    from datadoctor.baselines.cleanlab_wrap import compute_cleanlab_scores
    from datadoctor.baselines.deep_knn import compute_deep_knn_scores
    from datadoctor.baselines.simifeat import compute_simifeat_scores
    from datadoctor.fusion.rank_fusion import compute_rank_fusion
    from datadoctor.router.rules import assign_route_buckets
    from datadoctor.router.llm_judge import run_llm_judge
    from datadoctor.hygiene.scanner import scan_dataset_hygiene

    if dataset == "ag_news":
        artifact = load_ag_news(subsample_train=subsample)
    elif Path(dataset).exists():
        artifact = load_from_csv(dataset, text_col=text_col, label_col=label_col, split_col=split_col, true_label_col=true_label_col)
    else:
        console.print(f"[bold red]Unknown dataset: {dataset}[/bold red]")
        raise typer.Exit(code=1)

    # Feature extraction
    console.print("Extracting Backbone A & B features...")
    artifact.embeddings["A"] = extract_text_embeddings(artifact.raw_references, "minilm_l6")
    artifact.embeddings["B"] = extract_text_embeddings(artifact.raw_references, "bge_small")

    # OOF Probes
    console.print("Fitting OOF Probes on train split...")
    t_mask = artifact.train_mask
    artifact.oof_probs["A"] = compute_oof_probabilities(
        artifact.embeddings["A"][t_mask], artifact.given_labels[t_mask], len(artifact.class_names)
    )
    artifact.oof_probs["B"] = compute_oof_probabilities(
        artifact.embeddings["B"][t_mask], artifact.given_labels[t_mask], len(artifact.class_names)
    )

    # Views
    artifact.view_scores["v1"] = compute_v1_scores(artifact)
    artifact.view_scores["v2"] = compute_v2_scores(artifact, "A")
    artifact.view_scores["v2_B"] = compute_v2_scores(artifact, "B")
    artifact.view_scores["v3"] = compute_v3_scores(artifact)
    artifact.baseline_scores["loss_self_conf"] = artifact.view_scores["v1"].copy()
    artifact.baseline_scores["cleanlab_cl"] = compute_cleanlab_scores(artifact.given_labels[t_mask], artifact.oof_probs["A"])
    artifact.baseline_scores["deep_knn"] = compute_deep_knn_scores(artifact, "A")
    artifact.baseline_scores["simifeat_r"] = compute_simifeat_scores(artifact, "A")

    # Fusion & Routing
    compute_rank_fusion(artifact)
    assign_route_buckets(artifact)
    if run_judge:
        if artifact.modality != "text":
            raise typer.BadParameter("The Phase 4 LLM judge is restricted to text datasets (AG News).")
        effective_policy = degraded_reference_policy if mode == "real-use" else "noref"
        run_llm_judge(
            artifact,
            provider=llm_provider,
            prompt_mode=prompt_mode,
            degraded_reference_policy=effective_policy,
        )
        judge_meta = artifact.meta.get("llm_judge", {})
        if judge_meta.get("reference_pool_degraded"):
            console.print(
                "[bold yellow]WARNING: Reference pool degraded — one or more classes had no Tier-1/Tier-2 trusted medoid.[/bold yellow]"
            )
        console.print(f"LLM calls: {int((artifact.route_bucket == 'llm_judge').sum())} (hard capped at 2% by default)")

    # Export
    df = artifact.to_scores_dataframe()
    if mode == "real-use":
        # Latent clean labels and synthetic-noise indicators are benchmark-only;
        # retaining them in a real audit export would encourage label leakage.
        df = df.drop(columns=["true_label", "is_noisy"], errors="ignore")
    else:
        console.print("[yellow]Benchmark Mode: latent labels are exported only for offline evaluation.[/yellow]")
    df.to_parquet(output)
    console.print(f"[bold green]Saved {len(df)} ranked sample scores to {output}[/bold green]")
    hygiene_report = scan_dataset_hygiene(artifact)
    hygiene_path = Path(output).with_name(f"{Path(output).stem}_hygiene.csv")
    hygiene_report.to_dataframe().to_csv(hygiene_path, index=False)
    console.print(f"Saved {len(hygiene_report.to_dataframe())} hygiene issue rows to {hygiene_path}")


@app.command()
def hygiene(
    dataset: str = typer.Argument("ag_news", help="Dataset name ('ag_news', 'cifar10') or path to CSV"),
    subsample: Optional[int] = typer.Option(500, help="Subsample train size"),
    text_col: str = typer.Option("text", help="Text column for custom CSV input."),
    label_col: str = typer.Option("label", help="Label column for custom CSV input."),
    split_col: Optional[str] = typer.Option(None, help="Optional train/test split column."),
    output: Optional[str] = typer.Option(None, help="Optional CSV output path."),
):
    """Executes 3-pass hygiene scanner for exact duplicates, near-duplicates, and leakage."""
    from datadoctor.io.loaders import load_ag_news, load_from_csv
    from datadoctor.extractors.text import extract_text_embeddings
    from datadoctor.hygiene.scanner import scan_dataset_hygiene

    if dataset == "ag_news":
        artifact = load_ag_news(subsample_train=subsample)
    elif Path(dataset).exists():
        artifact = load_from_csv(dataset, text_col=text_col, label_col=label_col, split_col=split_col)
    else:
        console.print(f"[bold red]Dataset {dataset} not supported for quick hygiene demo[/bold red]")
        raise typer.Exit(code=1)

    artifact.embeddings["A"] = extract_text_embeddings(artifact.raw_references, "minilm_l6")
    report = scan_dataset_hygiene(artifact)
    if output:
        report.to_dataframe().to_csv(output, index=False)
        console.print(f"Saved hygiene issue rows to {output}")

    table = Table(title=f"Hygiene Report: {dataset}")
    table.add_column("Hygiene Metric", style="cyan")
    table.add_column("Count", style="magenta")

    for k, v in report.summary.items():
        table.add_row(k, str(v))

    console.print(table)


@app.command()
def export(
    scores: str = typer.Argument(..., help="Scores CSV or Parquet file."),
    database: str = typer.Option("review.sqlite", help="Append-only review database."),
    fingerprint: str = typer.Option(..., help="Dataset fingerprint used when recording decisions."),
    output: str = typer.Option("corrected.csv", help="Corrected CSV or Parquet output."),
):
    """Export latest reviewer decisions while preserving original score labels."""
    from datadoctor.review import ReviewStore, export_decisions
    corrected, audit_log = export_decisions(scores, ReviewStore(database), output, fingerprint=fingerprint)
    console.print(f"Saved {corrected} and {audit_log}")


if __name__ == "__main__":
    app()

