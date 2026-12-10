import json
from pathlib import Path
from typing import Literal, Optional
import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="DataDoctor: Multi-View Label-Error Detection & Hygiene CLI")
console = Console()


def _split_cols(value: Optional[str]) -> Optional[list]:
    """'a,b' -> ['a', 'b'] for --join-text (None stays None)."""
    if not value:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


@app.command()
def info():
    """Prints DataDoctor library information and environment status."""
    console.print("[bold green]DataDoctor[/bold green] v2.1.0")
    console.print("Agent-Ready Multi-View Label-Error Detection, Hygiene & Disagreement-Routed Repair")


@app.command()
def audit(
    dataset: str = typer.Argument(
        ..., help="Labelled text file (CSV, TSV, JSONL/JSON, .xlsx, Parquet, fastText/tab .txt, folder or zip of <label>/*.txt), or 'ag_news'."
    ),
    text_col: Optional[str] = typer.Option(None, help="Text column (default: auto-suggested)."),
    label_col: Optional[str] = typer.Option(None, help="Observed-label column (default: auto-suggested)."),
    split_col: Optional[str] = typer.Option(None, help="Train/test split column (default: auto-suggested). Without one every row is audited."),
    id_col: Optional[str] = typer.Option(None, help="Id column, kept for traceability (default: auto-suggested)."),
    join_text: Optional[str] = typer.Option(None, help="Join these comma-separated columns as the text, e.g. title,description."),
    header: Optional[bool] = typer.Option(None, "--header/--no-header", help="Force header-row detection for CSV/TSV (default: auto)."),
    true_label_col: Optional[str] = typer.Option(None, help="Clean-label column (benchmark mode only; ignored in real-use)."),
    mode: Literal["benchmark", "real-use"] = typer.Option(
        "real-use", help="benchmark exposes latent labels for evaluation; real-use never stores them."
    ),
    max_rows: Optional[int] = typer.Option(None, help="Audit a stratified sample of at most this many rows (default: all rows)."),
    quick: bool = typer.Option(False, help="Quick audit: a stratified 2,000-row sample (same as --max-rows 2000)."),
    multilingual: bool = typer.Option(False, help="Use the multilingual backbone profile for non-English text."),
    llm_provider: Literal["none", "mock", "groq", "gemini"] = typer.Option("mock", help="LLM judge provider for routed samples."),
    confirm_live: bool = typer.Option(False, help="Required to allow paid live LLM calls (groq/gemini)."),
    prompt_mode: Literal["blind", "anchored"] = typer.Option("blind", help="Blind is the benchmark default."),
    degraded_reference_policy: Literal["noref", "human_queue"] = typer.Option(
        "noref", help="Fallback policy when any class lacks a trusted medoid."
    ),
    router_mode: Literal["pairwise_v1v2", "spread3"] = typer.Option("pairwise_v1v2", help="Disagreement router."),
    runs_dir: Optional[str] = typer.Option(None, help="Where run directories go (default: runs/ or DATADOCTOR_RUNS_DIR)."),
    cache_dir: Optional[str] = typer.Option(None, help="Shared embedding cache (default: DATADOCTOR_CACHE_DIR or .cache/embeddings)."),
):
    """Audit a labelled text dataset and write a run directory (runs/<run_id>/)."""
    from datadoctor import service

    if quick and max_rows is None:
        max_rows = service.QUICK_AUDIT_ROWS
    settings = service.settings_for_profile(
        "multilingual" if multilingual else "english",
        mode=mode,
        llm_provider=llm_provider,
        prompt_mode=prompt_mode,
        degraded_reference_policy=degraded_reference_policy,
        router_mode=router_mode,
        max_rows=max_rows,
    )

    def _progress(stage: str, fraction: float, message: str) -> None:
        console.print(f"[dim][{fraction:5.0%}][/dim] {message}")

    console.print(f"[bold blue]Starting {mode} audit for {dataset}...[/bold blue]")
    try:
        if dataset == "ag_news" and not Path(dataset).exists():
            from datadoctor.io.loaders import load_ag_news

            settings.mode = "benchmark"
            subsample = max_rows or 20000  # the standard AG News benchmark subsample
            artifact = load_ag_news(subsample_train=subsample)
            run_id = service.compute_run_id(
                f"hf:fancyzhx/ag_news:subsample={subsample}:seed=42", service.ColumnMapping(), settings
            )
            result = service.run_audit_artifact(
                artifact, settings, run_id=run_id, input_info={"file_name": "ag_news (Hugging Face)"},
                runs_dir=runs_dir, cache_dir=cache_dir, cache_namespace="ag_news",
                confirm_live=confirm_live, progress_cb=_progress,
            )
        elif Path(dataset).exists():
            inspection = service.inspect_file(dataset, header=header)
            mapping = service.suggested_mapping(
                inspection, text_col=text_col, label_col=label_col, split_col=split_col, id_col=id_col,
                true_label_col=true_label_col, text_join=_split_cols(join_text),
            )
            if not mapping.label_col:
                console.print("[bold red]No label column found.[/bold red] Pass --label-col, or run `datadoctor hygiene` for a duplicate/leakage scan.")
                raise typer.Exit(code=1)
            console.print(
                f"Format: {inspection.format} (encoding {inspection.encoding or 'n/a'}); text column '{mapping.effective_text_col}', "
                f"label column '{mapping.label_col}'"
                + (f", split column '{mapping.split_col}'" if mapping.split_col else "")
            )
            plan = service.plan_audit(inspection, mapping, settings, cache_dir=cache_dir, runs_dir=runs_dir)
            console.print(("[bold yellow]" if plan.needs_choice else "[dim]") + plan.message + ("[/bold yellow]" if plan.needs_choice else "[/dim]"))
            if plan.needs_choice:
                console.print("[yellow]Running the full audit; stop it with Ctrl+C and rerun with --quick for the sample.[/yellow]")
            result = service.run_audit(
                dataset, mapping, settings, runs_dir=runs_dir, cache_dir=cache_dir,
                confirm_live=confirm_live, progress_cb=_progress, inspection=inspection,
            )
        else:
            console.print(f"[bold red]File not found: {dataset}[/bold red]")
            raise typer.Exit(code=1)
    except service.AuditError as exc:
        console.print(f"[bold red]Cannot audit {dataset}:[/bold red] {exc}")
        raise typer.Exit(code=1)

    run = result.run
    if result.reused:
        console.print("[yellow]An identical audit already exists; reusing it.[/yellow]")
    if run.get("mode") == "benchmark":
        console.print("[yellow]Benchmark Mode: latent labels are stored only for offline evaluation.[/yellow]")
    for warning in run.get("warnings", []):
        console.print(f"[bold yellow]WARNING:[/bold yellow] {warning}")
    table = Table(title=f"Audit {result.run_id}")
    table.add_column("Route bucket", style="cyan")
    table.add_column("Samples", style="magenta", justify="right")
    for bucket, count in sorted(run.get("bucket_counts", {}).items()):
        table.add_row(bucket, str(count))
    console.print(table)
    console.print(f"Estimated noise rate (estimate): {run['estimated_noise_rate']:.1%}")
    usage = run.get("llm_judge", {}).get("usage")
    if usage:
        console.print(f"LLM calls: {usage['calls']} (+{usage['cache_hits']} cached) of {run['n_train']} audited samples")
    console.print(f"[bold green]Run directory: {result.run_dir}[/bold green]")


@app.command()
def inspect(
    dataset: str = typer.Argument(..., help="File, folder or zip to inspect."),
    text_col: Optional[str] = typer.Option(None, help="Override the suggested text column."),
    label_col: Optional[str] = typer.Option(None, help="Override the suggested label column."),
    split_col: Optional[str] = typer.Option(None, help="Override the suggested split column."),
    id_col: Optional[str] = typer.Option(None, help="Override the suggested id column."),
    join_text: Optional[str] = typer.Option(None, help="Join these comma-separated columns as the text, e.g. title,description."),
    header: Optional[bool] = typer.Option(None, "--header/--no-header", help="Force header-row detection for CSV/TSV (default: auto)."),
    cache_dir: Optional[str] = typer.Option(None, help="Shared embedding cache, for the size estimate."),
):
    """Show the detected format, suggested columns, validation report and size estimate, without auditing."""
    from datadoctor import service

    try:
        inspection = service.inspect_file(dataset, header=header)
        mapping = service.suggested_mapping(
            inspection, text_col=text_col, label_col=label_col, split_col=split_col, id_col=id_col, text_join=_split_cols(join_text)
        )
        report = service.validate_input(inspection, mapping)
    except service.AuditError as exc:
        console.print(f"[bold red]Cannot read {dataset}:[/bold red] {exc}")
        raise typer.Exit(code=1)

    console.print(f"[bold]{inspection.path.name}[/bold]: {inspection.format}, encoding {inspection.encoding or 'n/a'}, {report.rows_read} rows")
    if "header" in inspection.details:
        console.print(
            f"Header row: {'yes' if inspection.details['header'] else 'no header row detected'} ({inspection.details['header_reason']})"
        )
    table = Table(title="Columns")
    table.add_column("Role", style="cyan")
    table.add_column("Column", style="magenta")
    table.add_column("Why")
    reasons = inspection.suggestion.reasons
    for role in ("text_col", "label_col", "split_col", "id_col"):
        value = getattr(mapping, role)
        table.add_row(role.replace("_col", ""), str(value) if value else "-", reasons.get(role, "your choice") if value else "")
    console.print(table)
    if mapping.text_join:
        console.print(f"Text: joining {' + '.join(mapping.text_join)} (your choice)")
    elif inspection.suggestion.text_join:
        cols = inspection.suggestion.text_join
        console.print(
            f"[cyan]Option:[/cyan] {inspection.suggestion.reasons['text_join']}. To do so: --join-text {','.join(cols)}"
        )
    console.print(f"Rows kept: {report.rows_kept} (dropped {report.dropped_empty_text} empty text, {report.dropped_missing_label} missing label)")
    if report.class_counts:
        console.print(f"Classes ({report.n_classes}): " + ", ".join(f"{k}={v}" for k, v in report.class_counts.items()))
    if report.split_counts:
        console.print("Split: " + ", ".join(f"{k}={v}" for k, v in report.split_counts.items()))
    console.print(f"Texts over {report.max_tokens} tokens: {report.long_texts} ({report.token_count_method})")
    for warning in report.warnings:
        console.print(f"[bold yellow]WARNING:[/bold yellow] {warning}")
    if report.language:
        lang = report.language
        console.print(
            f"Language check ({lang['method']}): {lang['non_english_fraction']:.0%} of {lang['texts_checked']} checked texts look non-English"
        )
    if report.can_audit_labels:
        plan = service.plan_audit(inspection, mapping, cache_dir=cache_dir)
        console.print(f"Size: {plan.message}")
        console.print("[bold green]Ready for a label audit.[/bold green]")
    else:
        console.print(f"[bold yellow]{report.blocking_reason}[/bold yellow]")


@app.command()
def hygiene(
    dataset: str = typer.Argument(..., help="File, folder or zip (labels not needed), or a dataset name: 'ag_news'."),
    text_col: Optional[str] = typer.Option(None, help="Text column (default: auto-suggested)."),
    split_col: Optional[str] = typer.Option(None, help="Optional train/test split column."),
    join_text: Optional[str] = typer.Option(None, help="Join these comma-separated columns as the text, e.g. title,description."),
    header: Optional[bool] = typer.Option(None, "--header/--no-header", help="Force header-row detection for CSV/TSV (default: auto)."),
    subsample: Optional[int] = typer.Option(500, help="Named datasets only: stratified train subsample (0 = full train split)."),
    output: Optional[str] = typer.Option(None, help="Also write the hygiene issue rows to this CSV."),
    runs_dir: Optional[str] = typer.Option(None, help="Where run directories go (default: runs/ or DATADOCTOR_RUNS_DIR)."),
    cache_dir: Optional[str] = typer.Option(None, help="Shared embedding cache (default: DATADOCTOR_CACHE_DIR or .cache/embeddings)."),
):
    """Scan for exact duplicates, near-duplicates and train/test leakage (no labels needed)."""
    import shutil

    from datadoctor import service

    try:
        if dataset in service.NAMED_HYGIENE_DATASETS and not Path(dataset).exists():
            _, report = service.scan_named_dataset_hygiene(dataset, subsample=subsample, cache_dir=cache_dir)
            summary = report.summary
            if output:
                Path(output).parent.mkdir(parents=True, exist_ok=True)
                report.to_dataframe().to_csv(output, index=False)
                console.print(f"Saved hygiene issue rows to {output}")
            run_dir = None
        elif not Path(dataset).exists():
            names = ", ".join(service.NAMED_HYGIENE_DATASETS)
            console.print(f"[bold red]{dataset} is not a file, folder or zip, nor a known dataset name ({names}).[/bold red]")
            raise typer.Exit(code=1)
        else:
            inspection = service.inspect_file(dataset, header=header)
            result = service.run_hygiene_only(
                dataset, text_col, split_col=split_col, text_join=_split_cols(join_text),
                runs_dir=runs_dir, cache_dir=cache_dir, inspection=inspection,
            )
            summary = result.run["hygiene_summary"]
            run_dir = result.run_dir
            if output:
                Path(output).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(run_dir / "hygiene.csv", output)
                console.print(f"Saved hygiene issue rows to {output}")
    except service.AuditError as exc:
        console.print(f"[bold red]Cannot scan {dataset}:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title=f"Hygiene Report: {Path(dataset).name}")
    table.add_column("Hygiene Metric", style="cyan")
    table.add_column("Count", style="magenta")
    for k, v in summary.items():
        table.add_row(k, str(v))
    console.print(table)
    if run_dir is not None:
        console.print(f"[bold green]Run directory: {run_dir}[/bold green]")


@app.command()
def export(
    run_dir: str = typer.Argument(..., help="Run directory (runs/<run_id>) to export."),
    policy: str = typer.Option(
        "reviewed_only",
        help="Which labels change: reviewed_only (default: reviewer decisions only), "
        "reviewed_plus_llm_accepted, or reviewed_plus_auto_flag. Reviewer decisions always win.",
    ),
    drop_exact_duplicates: bool = typer.Option(False, help="Drop later exact copies within a split (first copy kept)."),
    drop_test_leakage: bool = typer.Option(False, help="Drop test rows that duplicate a training row."),
    database: Optional[str] = typer.Option(None, help="Legacy: review database, when exporting a scores file."),
    fingerprint: Optional[str] = typer.Option(None, help="Legacy: dataset fingerprint, when exporting a scores file."),
    output: str = typer.Option("corrected.csv", help="Legacy: output path, when exporting a scores file."),
):
    """Write the corrected dataset, change list, dropped rows, audit log and report to <run_dir>/exports/."""
    from datadoctor import service

    target = Path(run_dir)
    if target.is_file() and fingerprint:
        # Pre-P4 form: a scores file plus a review database.
        from datadoctor.review import ReviewStore, export_decisions

        corrected, audit_log = export_decisions(target, ReviewStore(database or "review.sqlite"), output, fingerprint=fingerprint)
        console.print(f"Saved {corrected} and {audit_log}")
        return
    try:
        files = service.export_run(target, policy, drop_exact_duplicates=drop_exact_duplicates, drop_test_leakage=drop_test_leakage)
    except service.AuditError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1)
    log = json.loads(files["audit_log"].read_text(encoding="utf-8"))
    s = log["summary"]
    console.print(
        f"Policy {s['policy']}: {s['rows_exported']} of {s['rows_in_run']} rows exported, "
        f"{s['rows_changed']} labels changed, {s['rows_dropped']} rows dropped."
    )
    for warning in log.get("warnings", []):
        console.print(f"[yellow]{warning}[/yellow]")
    for path in files.values():
        console.print(f"  {path}")


@app.command()
def report(run_dir: str = typer.Argument(..., help="Run directory (runs/<run_id>).")):
    """Regenerate <run_dir>/exports/report.html (self-contained, works offline) and report.md."""
    from datadoctor import service

    try:
        files = service.build_report(run_dir)
    except service.AuditError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1)
    for path in files.values():
        console.print(f"Saved {path}")


@app.command("llm-status")
def llm_status():
    """Show which LLM judges can be used here. Live ones need an API key (environment or .env) and their SDK."""
    from datadoctor import service

    table = Table(title="LLM judge providers")
    for col in ("Provider", "Available", "Model", "Rate limit (req/min)", "Notes"):
        table.add_column(col)
    for st in service.llm_provider_status():
        table.add_row(st["provider"], "yes" if st["available"] else "no", str(st["model_id"] or "-"),
                      str(st["max_rpm"] or "-"), st["reason"])
    console.print(table)


@app.command("live-llm")
def live_llm(
    run_dir: str = typer.Argument(..., help="An audited run directory (runs/<run_id>)."),
    provider: str = typer.Option("groq", help="Live provider: groq or gemini."),
    confirm_live: bool = typer.Option(False, "--confirm-live", help="Make the planned paid calls. Without it, only the plan is shown."),
    max_calls: Optional[int] = typer.Option(None, help="Refuse to start if more calls than this would be needed."),
    cache_dir: Optional[str] = typer.Option(None, help="Embedding cache folder."),
    llm_cache: Optional[str] = typer.Option(None, help="LLM response cache database."),
):
    """Plan, then (with --confirm-live) run the live LLM judge on an audit's routed samples."""
    from datadoctor import service

    try:
        plan = service.plan_live_llm(run_dir, provider, llm_cache_path=llm_cache)
    except service.AuditError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1)
    console.print(plan.message)
    if not plan.available:
        raise typer.Exit(code=1)
    if not confirm_live:
        console.print(f"Nothing was sent. Re-run with --confirm-live to make these {plan.planned_calls} call(s).")
        return
    try:
        result = service.run_live_llm(run_dir, provider, confirm_live=True, max_calls=max_calls, cache_dir=cache_dir,
                                      llm_cache_path=llm_cache,
                                      progress_cb=lambda stage, frac, msg: console.print(f"[{frac:5.0%}] {msg}"))
    except service.AuditError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1)
    usage = (result.run.get("llm_judge") or {}).get("usage", {})
    console.print(f"Live run {result.run_id}: {usage.get('calls', 0)} calls, {usage.get('cache_hits', 0)} cache hits.")
    console.print(f"[bold green]Run directory: {result.run_dir}[/bold green]")


@app.command()
def serve(
    run: Optional[str] = typer.Option(None, "--run", help="Open this run directory (runs/<run_id>) as the default dataset."),
    port: int = typer.Option(8000, help="Port to listen on."),
    host: str = typer.Option("127.0.0.1", help="Interface to bind (default: this machine only)."),
    runs_dir: Optional[str] = typer.Option(None, help="Where run directories go (default: runs/ or DATADOCTOR_RUNS_DIR)."),
    demo_dir: Optional[str] = typer.Option(None, help="Folder of prebuilt demo runs (default: demo/)."),
    reports_dir: Optional[str] = typer.Option(None, help="Benchmark output shown under Research Results (default: reports/full)."),
    cache_dir: Optional[str] = typer.Option(None, help="Shared embedding cache (default: DATADOCTOR_CACHE_DIR or .cache/embeddings)."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not open a browser window."),
):
    """Start the local DataDoctor web app (nothing leaves this machine unless you run a live LLM judge)."""
    from pathlib import Path

    try:
        import uvicorn

        from datadoctor.api.app import create_app
    except ImportError as exc:
        console.print(f"[bold red]The web app needs the ui extra: pip install -e \".[ui]\" ({exc}).[/bold red]")
        raise typer.Exit(code=1)
    from datadoctor import service

    extra, default_ds = None, None
    if run:
        run_path = Path(run)
        if not service.run_is_complete(run_path):
            console.print(f"[bold red]{run} is not a complete DataDoctor run directory.[/bold red]")
            raise typer.Exit(code=1)
        default_ds = run_path.resolve().name
        extra = {default_ds: run_path.resolve()}
    application = create_app(
        runs_dir=Path(runs_dir) if runs_dir else None,
        demo_dir=Path(demo_dir) if demo_dir else None,
        reports_dir=Path(reports_dir) if reports_dir else None,
        cache_dir=Path(cache_dir) if cache_dir else None,
        extra=extra,
        default_ds=default_ds,
    )
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}/"
    console.print(f"[bold green]DataDoctor is running at {url}[/bold green] (Ctrl+C to stop)")
    if not no_browser:
        import threading
        import webbrowser

        threading.Timer(1.0, lambda: webbrowser.open(url + (f"d/{default_ds}" if default_ds else ""))).start()
    uvicorn.run(application, host=host, port=port, log_level="warning")


DEMO_AG_NAME = "ag_news_asym20_seed42"
DEMO_DEV_NAME = "dev_synthetic"


def _load_demo_builder():
    """The repo's scripts/build_demo.py as a module (the development demo is built from the synthetic smoke provider)."""
    import importlib.util
    from pathlib import Path

    builder = Path(__file__).resolve().parents[1] / "scripts" / "build_demo.py"
    if not builder.exists():
        return None
    spec = importlib.util.spec_from_file_location("datadoctor_build_demo", builder)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ensure_demo(demo_root) -> str:
    """The demo run to open: the AG News demo if it has been built, else the development demo (built here, offline)."""
    from pathlib import Path

    from datadoctor import service

    demo_root = Path(demo_root)
    for name in (DEMO_AG_NAME, DEMO_DEV_NAME):
        if service.run_is_complete(demo_root / name):
            return name
    module = _load_demo_builder()
    if module is None:
        console.print(f"[bold red]No demo found in {demo_root} and the demo builder is not available in this install.[/bold red]")
        raise typer.Exit(code=1)
    console.print(f"No demo found in {demo_root}: building the development demo from synthetic data (offline, once; about a minute).")
    module.build_dev_demo(demo_root)
    return DEMO_DEV_NAME


@app.command()
def demo(
    port: int = typer.Option(8000, help="Port to listen on."),
    host: str = typer.Option("127.0.0.1", help="Interface to bind (default: this machine only)."),
    demo_dir: Optional[str] = typer.Option(None, help="Folder of prebuilt demo runs (default: demo/)."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not open a browser window."),
):
    """Open the demo: the AG News demo when built, otherwise the development demo (synthetic data, clearly labelled). Works offline."""
    from pathlib import Path

    from datadoctor.api.app import DEFAULT_DEMO_DIR

    root = Path(demo_dir) if demo_dir else DEFAULT_DEMO_DIR
    name = _ensure_demo(root)
    kind = "AG News demo" if name == DEMO_AG_NAME else "development demo (synthetic data)"
    console.print(f"Opening the {kind} from {root}.")
    serve(run=None, port=port, host=host, runs_dir=None, demo_dir=str(root), reports_dir=None, cache_dir=None, no_browser=no_browser)


if __name__ == "__main__":
    app()

