"""WP3 LLM Judge evaluation pipeline (E1 clean-test accuracy, E2 routing, E3 relabel, E3b budget)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd
from scipy.stats import binomtest

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.run_grid import load_grid_config
from benchmarks.runner.io import atomic_write_csv, atomic_write_json, write_run_manifest
from benchmarks.runner.cache import resolve_embedding_cache_dir
from benchmarks.runner.providers import make_provider
from datadoctor.baselines.cleanlab_wrap import estimate_confident_joint_and_noise_rate
from datadoctor.detectors.oof_probe import compute_oof_probabilities
from datadoctor.detectors.v1_self_conf import compute_v1_scores
from datadoctor.detectors.v2_knn import build_knn_index, compute_v2_scores
from datadoctor.detectors.v3_cross_probe import compute_v3_scores
from datadoctor.evaluation.bootstrap import compute_bootstrap_ci
from datadoctor.evaluation.budget_curve import evaluate_review_budget_curve
from datadoctor.fusion.rrf import compute_rrf_fusion
from datadoctor.noise.injectors import inject_noise_into_artifact
from datadoctor.router.llm_config import compute_prompt_hash, compute_virtual_cost_usd, load_llm_config
from datadoctor.router.llm_judge import (
    ANCHORED_NOREF_PROMPT_TEMPLATE,
    ANCHORED_PROMPT_TEMPLATE,
    BLIND_NOREF_PROMPT_TEMPLATE,
    BLIND_PROMPT_TEMPLATE,
    PARSER_VERSION,
    extract_clean_medoids,
    run_llm_judge,
)
from datadoctor.router.percentile_router import assign_route_buckets
from datadoctor.router.sqlite_cache import LLMCacheDB
from datadoctor.schema import DatasetArtifact


def _exact_mcnemar_pvalue(llm_correct: np.ndarray, ens_correct: np.ndarray) -> float:
    b = int(np.sum(llm_correct & ~ens_correct))
    c = int(np.sum(~llm_correct & ens_correct))
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue)


def _acc_with_ci(correct_mask: np.ndarray, seed: int = 42) -> Tuple[float, float, float]:
    n = len(correct_mask)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    arr = correct_mask.astype(np.float64)
    if n == 1:
        val = float(arr[0])
        return val, val, val
    return compute_bootstrap_ci(lambda y, _: float(np.mean(y)), arr, arr, n_bootstraps=500, seed=seed)


def _stratified_test_slice(artifact: DatasetArtifact, n_sample: int, seed: int = 42) -> np.ndarray:
    """Return stratified test-local indices from the clean test split (seed-deterministic)."""
    test_mask = artifact.test_mask
    y_test = artifact.true_labels[test_mask] if artifact.true_labels is not None else artifact.given_labels[test_mask]
    n_test = len(y_test)
    if n_sample >= n_test:
        return np.arange(n_test, dtype=np.int64)
    n_classes = len(artifact.class_names)
    rng = np.random.default_rng(seed)
    per_class = max(1, n_sample // max(1, n_classes))
    selected: List[int] = []
    for c in range(n_classes):
        c_idx = np.flatnonzero(y_test == c)
        take = min(per_class, len(c_idx))
        if take > 0:
            selected.extend(rng.choice(c_idx, size=take, replace=False).tolist())
    return np.sort(np.array(selected, dtype=np.int64))


def _test_only_artifact_for_e1(
    base_artifact: DatasetArtifact,
    test_slice_idx: np.ndarray,
    *,
    clean_train_medoid_ref: Optional[Tuple[str, str]] = None,
) -> DatasetArtifact:
    """Construct a standalone text artifact wrapping the isolated E1 clean-test slice."""
    test_indices_global = np.flatnonzero(base_artifact.test_mask)[test_slice_idx]
    n_slice = len(test_indices_global)
    y_slice = (
        base_artifact.true_labels[test_indices_global]
        if base_artifact.true_labels is not None
        else base_artifact.given_labels[test_indices_global]
    ).astype(np.int64)
    refs_slice = [base_artifact.raw_references[int(i)] for i in test_indices_global]
    hashes_slice = base_artifact.sha1_hashes[test_indices_global].copy()
    emb_a = base_artifact.embeddings["A"][test_indices_global].copy()

    # Build a self-contained artifact where the isolated test slice is the target pool for run_llm_judge
    art = DatasetArtifact(
        dataset_name=f"{base_artifact.dataset_name}_e1_cleantest",
        modality="text",
        sample_ids=np.arange(n_slice, dtype=np.int64),
        split=np.array(["train"] * n_slice),
        raw_references=refs_slice,
        sha1_hashes=hashes_slice,
        class_names=list(base_artifact.class_names),
        given_labels=y_slice.copy(),
        true_labels=y_slice.copy(),
        is_noisy=np.zeros(n_slice, dtype=bool),
        embeddings={"A": emb_a},
    )
    art.route_bucket = np.array(["llm_judge"] * n_slice, dtype="<U12")
    return art


def _score_train_artifact(art: DatasetArtifact, config: Dict[str, Any], seed: int) -> None:
    t_mask = art.train_mask
    labels = art.given_labels[t_mask]
    n_classes = len(art.class_names)
    art.oof_probs["A"] = compute_oof_probabilities(art.embeddings["A"][t_mask], labels, n_classes, seed=seed)
    art.oof_probs["B"] = compute_oof_probabilities(art.embeddings["B"][t_mask], labels, n_classes, seed=seed)
    cj_mat, eta_hat = estimate_confident_joint_and_noise_rate(labels, art.oof_probs["A"])
    art.estimated_noise_rate = float(eta_hat)
    art.meta["confident_joint"] = cj_mat
    k_default = int(config["detectors"]["knn_k_default"])
    kappa_default = int(config["detectors"]["rrf_k_default"])
    art.knn_cache["A"] = build_knn_index(art.embeddings["A"][t_mask], art.sha1_hashes[t_mask], k_max=max(k_default, 15))
    art.view_scores["v1"] = compute_v1_scores(art)
    art.view_scores["v2"] = compute_v2_scores(art, "A", k=k_default)
    art.view_scores["v3"] = compute_v3_scores(art)
    compute_rrf_fusion(art, kappa=kappa_default)
    art.validate("scored")


def _run_e1_single_protocol(
    e1_art: DatasetArtifact,
    *,
    protocol: str,
    reference_block: str,
    medoids_hash: str,
    provider: str,
    model_id: str,
    temperature: float,
    cache_db: LLMCacheDB,
    llm_cfg: Dict[str, Any],
    rate_limiter,
    client,
    source_dataset: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run zero-shot (E1a) or reference-assisted (E1b) judge on the isolated clean test slice."""
    from datadoctor.router.llm_judge import _live_completion, _parse_response, DeterministicMockLLMClient
    from datadoctor.router.llm_config import call_with_retry

    use_refs = protocol == "reference_assisted" and bool(reference_block)
    template = BLIND_PROMPT_TEMPLATE if use_refs else BLIND_NOREF_PROMPT_TEMPLATE
    prompt_mode = "blind" if use_refs else "blind_noref"
    mhash = medoids_hash if use_refs else "noref"
    prompt_hash = compute_prompt_hash(template, temperature=temperature, parser_version=PARSER_VERSION)

    names = ', '.join(f'"{name}"' for name in e1_art.class_names)
    to_index = {name.casefold(): i for i, name in enumerate(e1_art.class_names)}
    active_client = client or (DeterministicMockLLMClient(e1_art.class_names) if provider == "mock" else None)

    n = len(e1_art.sample_ids)
    preds = np.full(n, -1, dtype=np.int64)
    confs = np.zeros(n, dtype=np.float32)
    y_true = e1_art.true_labels

    calls = 0
    hits = 0
    in_tok = 0
    out_tok = 0
    parse_errors = 0

    for idx in range(n):
        sha1 = str(e1_art.sha1_hashes[idx])
        cached = cache_db.get(sha1, mhash, model_id, prompt_mode, prompt_hash=prompt_hash)
        if cached is None:
            prompt = template.format(
                class_names=names,
                reference_block=reference_block,
                target_text=str(e1_art.raw_references[idx]).replace('"', "\\\""),
            )
            rate_limiter.acquire()
            if active_client is not None:
                raw, it, ot = call_with_retry(lambda p=prompt: active_client.complete(p, model_id=model_id))
            else:
                raw, it, ot = call_with_retry(lambda p=prompt: _live_completion(provider, model_id, p, temperature=temperature))
            calls += 1
            in_tok += int(it)
            out_tok += int(ot)
            lbl_opt, conf, rat = _parse_response(raw, e1_art.class_names)
            if lbl_opt is None:
                parse_errors += 1
                lbl_cache = ""
            else:
                lbl_cache = lbl_opt
            cache_db.put(sha1, mhash, model_id, prompt_mode, prompt, raw, lbl_cache, conf, rat, it, ot, prompt_hash=prompt_hash)
        else:
            hits += 1
            lbl_cache = str(cached["suggested_label"])
            conf = float(cached["confidence"])
            if not lbl_cache or lbl_cache.casefold() not in to_index:
                parse_errors += 1

        preds[idx] = to_index.get(lbl_cache.casefold(), -1) if lbl_cache else -1
        confs[idx] = conf

    c = len(e1_art.class_names)
    cm = np.zeros((c, c), dtype=int)
    for yt, yp in zip(y_true, preds):
        if 0 <= yp < c:
            cm[int(yt), int(yp)] += 1

    per_class_acc: Dict[str, float] = {}
    for ci, cname in enumerate(e1_art.class_names):
        cmask = y_true == ci
        per_class_acc[f"acc_class_{cname}"] = float(np.mean(preds[cmask] == ci)) if np.any(cmask) else float("nan")

    row = {
        "dataset": source_dataset,
        "protocol": protocol,
        "prompt_mode": prompt_mode,
        "reference_assisted": use_refs,
        "n_samples": int(n),
        "accuracy": float(np.mean(preds == y_true)),
        "parse_error_rate": float(parse_errors / max(1, n)),
        "mean_confidence": float(np.mean(confs)),
        **per_class_acc,
        "confusion_matrix": json.dumps(cm.tolist()),
    }
    usage = {"calls": calls, "cache_hits": hits, "input_tokens": in_tok, "output_tokens": out_tok}
    return row, usage


def run_llm_evaluation(
    config: Dict[str, Any],
    *,
    grid_dir: Path,
    output_dir: Path,
    provider: str = "mock",
    confirm_live: bool = False,
    max_calls: Optional[int] = None,
    provider_override: Optional[str] = None,
    client=None,
    cache_dir: Optional[Path] = None,
    cli_args: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute E1, E2, E3, and E3b LLM Judge evaluation."""
    run_started = datetime.now(timezone.utc).isoformat()
    if provider != "mock" and not confirm_live:
        raise ValueError(f"Live provider {provider!r} requires --confirm-live.")

    llm_cfg = load_llm_config()
    provider_cfg = llm_cfg["providers"][provider]
    model_id = str(provider_cfg["model_id"])
    temperature = float(provider_cfg.get("temperature", 0.0))

    from datadoctor.router.llm_config import TokenBucketRateLimiter

    limiter = TokenBucketRateLimiter(float(provider_cfg.get("max_rpm", 100000)))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_db = LLMCacheDB(output_dir / "llm_cache.db")

    eval_cfg = config.get("llm_eval") or {}
    ds_name = str(eval_cfg.get("dataset", "ag_news"))
    cells_spec = eval_cfg.get("cells") or {}
    noise_types = [str(x) for x in cells_spec.get("noise_types", ["symmetric", "asymmetric", "idn"])]
    noise_rates = [float(x) for x in cells_spec.get("noise_rates", [0.20])]
    seeds = [int(x) for x in cells_spec.get("seeds", [42])]
    router_modes = [str(x) for x in eval_cfg.get("router_modes", ["pairwise_v1v2", "spread3"])]
    prompt_modes = [str(x) for x in eval_cfg.get("prompt_modes", ["blind"])]
    strategies = [str(x) for x in eval_cfg.get("routing_strategies", ["disagreement", "top_b_rrf", "random_b"])]
    clean_test_n = int(eval_cfg.get("clean_test_sample", 500))

    emb_cache_dir = resolve_embedding_cache_dir(grid_dir, cache_dir)
    embedding_cache_stats: Dict[str, Dict[str, int]] = {}
    art_provider = make_provider(ds_name, config, provider_override=provider_override)

    # Prepare cells & routing union upfront so we can enforce --max-calls before any provider call
    prepared_cells: List[Tuple[Dict[str, Any], DatasetArtifact]] = []
    for nt in noise_types:
        for nr in noise_rates:
            for seed in seeds:
                cell = {"dataset": ds_name, "noise_type": nt, "noise_rate": nr, "seed": seed}
                art = art_provider.load(cell, emb_cache_dir, cache_stats=embedding_cache_stats)
                inject_noise_into_artifact(art, nt, nr, seed=seed)
                _score_train_artifact(art, config, seed)
                prepared_cells.append((cell, art))

    # Build clean reference medoids on clean base artifact for E1b
    clean_base = art_provider.load(
        {"dataset": ds_name, "noise_type": "symmetric", "noise_rate": 0.20, "seed": 42},
        emb_cache_dir,
        cache_stats=embedding_cache_stats,
    )
    _score_train_artifact(clean_base, config, seed=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, e1_ref_block, e1_medoids_hash, _ = extract_clean_medoids(clean_base)

    test_slice = _stratified_test_slice(clean_base, clean_test_n, seed=int(config["datasets"][ds_name].get("data_seed", 42)))
    e1_art = _test_only_artifact_for_e1(clean_base, test_slice)

    # Estimate planned uncached calls for E1 + E3 before first call
    e1_uncached = 0
    h_noref = compute_prompt_hash(BLIND_NOREF_PROMPT_TEMPLATE, temperature=temperature, parser_version=PARSER_VERSION)
    h_ref = compute_prompt_hash(BLIND_PROMPT_TEMPLATE, temperature=temperature, parser_version=PARSER_VERSION)
    for sha in e1_art.sha1_hashes:
        if cache_db.get(str(sha), "noref", model_id, "blind_noref", prompt_hash=h_noref) is None:
            e1_uncached += 1
        if e1_ref_block:
            if cache_db.get(str(sha), e1_medoids_hash, model_id, "blind", prompt_hash=h_ref) is None:
                e1_uncached += 1

    # Also precompute unions for each cell/prompt_mode
    cell_plans: List[Dict[str, Any]] = []
    e3_uncached = 0
    seen_planned: set[Tuple[str, str, str, str]] = set()
    for cell, art in prepared_cells:
        n_train = art.n_train
        fused = np.asarray(art.fused_score, dtype=np.float64)
        rrf_order = np.argsort(-fused, kind="mergesort")
        cell_hashes = art.sha1_hashes[art.train_mask]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, _, mhash, status = extract_clean_medoids(art)
        degraded = bool(status["degraded"])
        effective_mhash = "noref" if degraded else mhash

        mode_routed_map: Dict[str, Dict[str, np.ndarray]] = {}
        union_set: set[int] = set()
        for rmode in router_modes:
            assign_route_buckets(
                art,
                budget_cap_fraction=float(llm_cfg.get("budget_cap_fraction", 0.02)),
                recompute_eta_from_confident_joint=False,
                router_mode="spread3" if rmode == "spread3" else "pairwise_v1v2",
            )
            dis_idx = np.flatnonzero(art.route_bucket == "llm_judge")
            n_routed = len(dis_idx)
            mode_routed_map[rmode] = {
                "disagreement": dis_idx,
                "top_b_rrf": rrf_order[:n_routed],
                "random_b": np.random.default_rng(cell["seed"]).choice(n_train, size=n_routed, replace=False)
                if n_routed > 0
                else np.empty(0, dtype=np.int64),
                "_route_bucket": art.route_bucket.copy(),
            }
            for strat in strategies:
                if strat in mode_routed_map[rmode]:
                    union_set.update(mode_routed_map[rmode][strat].tolist())

        union_indices = np.array(sorted(union_set), dtype=np.int64)
        for pmode in prompt_modes:
            eff_pmode = f"{pmode}_noref" if degraded else pmode
            tmpl = (
                (BLIND_NOREF_PROMPT_TEMPLATE if pmode == "blind" else ANCHORED_NOREF_PROMPT_TEMPLATE)
                if degraded
                else (BLIND_PROMPT_TEMPLATE if pmode == "blind" else ANCHORED_PROMPT_TEMPLATE)
            )
            phash = compute_prompt_hash(tmpl, temperature=temperature, parser_version=PARSER_VERSION)
            for idx in union_indices:
                k_tuple = (str(cell_hashes[idx]), effective_mhash, eff_pmode, phash)
                if k_tuple not in seen_planned and cache_db.get(k_tuple[0], k_tuple[1], model_id, k_tuple[2], prompt_hash=k_tuple[3]) is None:
                    seen_planned.add(k_tuple)
                    e3_uncached += 1

        cell_plans.append({"cell": cell, "artifact": art, "mode_routed_map": mode_routed_map, "union_indices": union_indices})

    planned_calls = e1_uncached + e3_uncached
    est_virtual_cost = compute_virtual_cost_usd(planned_calls * 200, planned_calls * 40, provider_cfg)
    print(f"[LLM Eval] Provider={provider} model={model_id} planned_uncached_calls={planned_calls} est_virtual_cost_usd=${est_virtual_cost:.4f}")
    if max_calls is not None and planned_calls > int(max_calls):
        raise SystemExit(f"Planned uncached calls ({planned_calls}) exceed --max-calls ({max_calls}). Aborting before first call.")

    total_usage = {"calls": 0, "cache_hits": 0, "input_tokens": 0, "output_tokens": 0}

    # --- E1: Clean-test classification accuracy ---
    e1_rows: List[Dict[str, Any]] = []
    for proto in ("zero_shot", "reference_assisted"):
        row, u = _run_e1_single_protocol(
            e1_art,
            protocol=proto,
            reference_block=e1_ref_block,
            medoids_hash=e1_medoids_hash,
            provider=provider,
            model_id=model_id,
            temperature=temperature,
            cache_db=cache_db,
            llm_cfg=llm_cfg,
            rate_limiter=limiter,
            client=client,
            source_dataset=ds_name,
        )
        e1_rows.append(row)
        for k in total_usage:
            total_usage[k] += int(u[k])
    e1_df = pd.DataFrame(e1_rows)
    atomic_write_csv(e1_df, output_dir / "llm_clean_test.csv")

    # --- E2: Routing precision summary ---
    routing_csv = Path(grid_dir) / "routing_results.csv"
    e2_df = pd.DataFrame()
    if routing_csv.exists():
        rdf = pd.read_csv(routing_csv)
        group_cols = [c for c in ("dataset", "noise_type", "noise_rate", "router_mode", "spread_delta", "strategy") if c in rdf.columns]
        num_cols = [c for c in ("n_candidates", "n_routed", "budget", "coverage", "precision", "recall") if c in rdf.columns]
        if group_cols and num_cols:
            e2_df = rdf.groupby(group_cols, as_index=False)[num_cols].mean()
            atomic_write_csv(e2_df, output_dir / "llm_routing_summary.csv")

    # --- E3 & E3b: LLM vs Ensemble relabelling + budget curves ---
    e3_rows: List[Dict[str, Any]] = []
    e3b_rows: List[Dict[str, Any]] = []

    for plan in cell_plans:
        cell = plan["cell"]
        art: DatasetArtifact = plan["artifact"]
        union_indices: np.ndarray = plan["union_indices"]
        mode_routed_map = plan["mode_routed_map"]

        t_mask = art.train_mask
        n_train = art.n_train
        given_train = art.given_labels[t_mask]
        true_train = art.true_labels[t_mask]
        is_noisy = art.is_noisy
        probs_sum = np.asarray(art.oof_probs["A"], dtype=np.float64) + np.asarray(art.oof_probs["B"], dtype=np.float64)
        ens_incl_pred = np.argmax(probs_sum, axis=1)
        probs_excl = probs_sum.copy()
        probs_excl[np.arange(n_train), given_train] = -np.inf
        ens_excl_pred = np.argmax(probs_excl, axis=1)

        for pmode in prompt_modes:
            # Call judge once on the union of routed samples
            union_bucket = np.full(n_train, "auto_clear", dtype="<U12")
            if union_indices.size > 0:
                union_bucket[union_indices] = "llm_judge"
            art.route_bucket = union_bucket
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                run_llm_judge(
                    art,
                    provider=provider,
                    model_id=model_id,
                    cache_db=cache_db,
                    prompt_mode=pmode,
                    client=client,
                    llm_config=llm_cfg,
                    rate_limiter=limiter,
                )
            j_usage = art.meta["llm_judge"]["usage"]
            for k in total_usage:
                total_usage[k] += int(j_usage[k])

            llm_lbl = np.asarray(art.llm_suggested_label, dtype=np.int64)
            llm_conf = np.asarray(art.llm_confidence, dtype=np.float64)
            min_conf = float(llm_cfg.get("min_confidence_to_relabel", 0.60))

            for rmode in router_modes:
                for strat in strategies:
                    if strat not in mode_routed_map[rmode]:
                        continue
                    sel = mode_routed_map[rmode][strat]
                    n_sel = len(sel)
                    corrupt_sel = sel[is_noisy[sel]] if n_sel > 0 else np.empty(0, dtype=np.int64)
                    clean_sel = sel[~is_noisy[sel]] if n_sel > 0 else np.empty(0, dtype=np.int64)

                    llm_c = (llm_lbl[corrupt_sel] == true_train[corrupt_sel]) if len(corrupt_sel) > 0 else np.empty(0, dtype=bool)
                    ens_ex_c = (ens_excl_pred[corrupt_sel] == true_train[corrupt_sel]) if len(corrupt_sel) > 0 else np.empty(0, dtype=bool)
                    ens_in_c = (ens_incl_pred[corrupt_sel] == true_train[corrupt_sel]) if len(corrupt_sel) > 0 else np.empty(0, dtype=bool)

                    acc_llm, acc_llm_lo, acc_llm_hi = _acc_with_ci(llm_c, seed=cell["seed"])
                    acc_ex, acc_ex_lo, acc_ex_hi = _acc_with_ci(ens_ex_c, seed=cell["seed"])
                    acc_in, acc_in_lo, acc_in_hi = _acc_with_ci(ens_in_c, seed=cell["seed"])

                    accepted_sel = ((llm_lbl[sel] >= 0) & (llm_conf[sel] >= min_conf)) if n_sel > 0 else np.empty(0, dtype=bool)
                    harm_llm = (
                        float(np.mean((llm_lbl[clean_sel] >= 0) & (llm_conf[clean_sel] >= min_conf) & (llm_lbl[clean_sel] != given_train[clean_sel])))
                        if len(clean_sel) > 0
                        else float("nan")
                    )

                    e3_rows.append(
                        {
                            **cell,
                            "router_mode": rmode,
                            "prompt_mode": pmode,
                            "strategy": strat,
                            "n_routed": int(n_sel),
                            "n_routed_corrupted": int(len(corrupt_sel)),
                            "n_routed_clean": int(len(clean_sel)),
                            "coverage": float(np.mean(accepted_sel)) if n_sel > 0 else 0.0,
                            "acc_llm": acc_llm,
                            "acc_llm_ci_low": acc_llm_lo,
                            "acc_llm_ci_high": acc_llm_hi,
                            "acc_ensemble_excl": acc_ex,
                            "acc_ensemble_excl_ci_low": acc_ex_lo,
                            "acc_ensemble_excl_ci_high": acc_ex_hi,
                            "acc_ensemble_incl": acc_in,
                            "acc_ensemble_incl_ci_low": acc_in_lo,
                            "acc_ensemble_incl_ci_high": acc_in_hi,
                            "mcnemar_p_vs_excl": _exact_mcnemar_pvalue(llm_c, ens_ex_c) if len(corrupt_sel) > 0 else 1.0,
                            "mcnemar_p_vs_incl": _exact_mcnemar_pvalue(llm_c, ens_in_c) if len(corrupt_sel) > 0 else 1.0,
                            "harm_llm": harm_llm,
                            "harm_ensemble_excl": 1.0 if len(clean_sel) > 0 else float("nan"),
                        }
                    )

                # E3b: Budget curves under both D4 policies at b in {0.01, 0.02}
                art.route_bucket = mode_routed_map[rmode]["_route_bucket"].copy()
                for policy in ("demote", "ignore"):
                    curves = evaluate_review_budget_curve(
                        art,
                        budgets=(0.01, 0.02),
                        modes=("oracle_relabel", "ensemble_argmax_relabel", "llm_relabel"),
                        backbone_key="A",
                        llm_confirmed_policy=policy,
                    )
                    for m_name, bvals in curves.items():
                        for b_val, acc in bvals.items():
                            e3b_rows.append(
                                {
                                    **cell,
                                    "router_mode": rmode,
                                    "prompt_mode": pmode,
                                    "llm_confirmed_policy": policy,
                                    "mode": m_name,
                                    "budget": float(b_val),
                                    "clean_test_accuracy": float(acc),
                                }
                            )

    e3_df = pd.DataFrame(e3_rows)
    e3b_df = pd.DataFrame(e3b_rows)
    atomic_write_csv(e3_df, output_dir / "llm_relabel_comparison.csv")
    atomic_write_csv(e3b_df, output_dir / "llm_budget_curves.csv")

    usage_out = {
        "provider": provider,
        "model_id": model_id,
        "planned_uncached_calls": int(planned_calls),
        **total_usage,
        "virtual_cost_usd": float(compute_virtual_cost_usd(total_usage["input_tokens"], total_usage["output_tokens"], provider_cfg)),
        "cache_db_summary": cache_db.get_token_summary(),
        "embedding_cache_dir": str(emb_cache_dir.resolve()),
        "embedding_cache_stats": embedding_cache_stats,
    }
    atomic_write_json(usage_out, output_dir / "llm_usage.json")
    write_run_manifest(
        output_dir,
        config_path=None,
        config=config,
        cli_args=cli_args or {},
        started_at=run_started,
        finished_at=datetime.now(timezone.utc).isoformat(),
        n_cells_completed=len(prepared_cells),
        n_cells_skipped=0,
        cache_dir=emb_cache_dir,
        cache_stats=embedding_cache_stats,
    )
    return {"e1": e1_df, "e2": e2_df, "e3": e3_df, "e3b": e3b_df, "usage": usage_out}


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run WP3 LLM Judge evaluation (E1-E3b).")
    parser.add_argument("--config", default="configs/grid.yaml")
    parser.add_argument("--grid-dir", default="reports/full")
    parser.add_argument("--output-dir", default="reports/full/llm_mock")
    parser.add_argument("--cache-dir", help="Shared embedding cache directory (default: DATADOCTOR_CACHE_DIR or <repo>/.cache/embeddings).")
    parser.add_argument("--provider", choices=["mock", "groq", "gemini"], default="mock")
    parser.add_argument("--confirm-live", action="store_true", help="Required for groq/gemini live API calls.")
    parser.add_argument("--max-calls", type=int, help="Abort if planned uncached calls exceed this cap.")
    parser.add_argument("--synthetic-provider", action="store_true", help="Force SyntheticProvider (smoke/offline).")
    args = parser.parse_args(argv)

    config = load_grid_config(args.config)
    run_llm_evaluation(
        config,
        grid_dir=Path(args.grid_dir),
        output_dir=Path(args.output_dir),
        provider=args.provider,
        confirm_live=args.confirm_live,
        max_calls=args.max_calls,
        provider_override="synthetic" if args.synthetic_provider else None,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        cli_args=vars(args),
    )
    print(f"Wrote WP3 LLM evaluation outputs to {Path(args.output_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
