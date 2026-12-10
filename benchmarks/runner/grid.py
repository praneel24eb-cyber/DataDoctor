"""Grid expansion, resumable loop, and CSV concatenation for benchmark runs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from benchmarks.runner.cell import run_cell
from benchmarks.runner.io import (
    atomic_write_csv,
    cell_is_done,
    make_cell_id,
    write_cell_outputs,
    write_run_manifest,
)
from benchmarks.runner.providers import make_provider
from benchmarks.runner.cache import resolve_embedding_cache_dir


def expand_synthetic_cells(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for dataset_name, dataset in (config.get("datasets") or {}).items():
        for noise_type in config["synthetic_grid"]["noise_types"]:
            for noise_rate in config["synthetic_grid"]["noise_rates"]:
                for seed in config["random_seeds"]:
                    rows.append(
                        {
                            "dataset": str(dataset_name),
                            "modality": str(dataset["modality"]),
                            "noise_type": str(noise_type),
                            "noise_rate": float(noise_rate),
                            "seed": int(seed),
                            "benchmark_kind": "synthetic",
                        }
                    )
    return rows


def expand_real_noise_cells(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    spec = config.get("real_noise_grid")
    if not spec:
        return []
    return [
        {
            "dataset": str(spec["dataset"]),
            "modality": "vision",
            "label_type": str(label_type),
            "seed": int(seed),
            "benchmark_kind": "real_noise",
        }
        for label_type in spec["label_sets"]
        for seed in spec["cv_seeds"]
    ]


def _parse_only_cells(expr: Optional[str]) -> Dict[str, str]:
    if not expr:
        return {}
    filters: Dict[str, str] = {}
    for token in expr.split(","):
        token = token.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError(f"Invalid --only-cells filter {token!r}; expected key=value.")
        k, v = token.split("=", 1)
        filters[k.strip()] = v.strip()
    return filters


def _cell_matches_filters(cell: Dict[str, Any], filters: Dict[str, str]) -> bool:
    for k, expected in filters.items():
        if k not in cell:
            return False
        actual = cell[k]
        if isinstance(actual, float):
            try:
                if abs(actual - float(expected)) > 1e-9:
                    return False
            except ValueError:
                return False
        elif str(actual) != expected:
            return False
    return True


def expand_cells(
    config: Dict[str, Any],
    *,
    datasets: Optional[Sequence[str]] = None,
    only_cells: Optional[str] = None,
    max_cells: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Expand synthetic and real-noise cells, applying dataset/filter/cap selection."""
    available = set(config.get("datasets") or {})
    if config.get("real_noise_grid"):
        available.add(str(config["real_noise_grid"]["dataset"]))
    allowed = set(datasets) if datasets else available
    unknown = allowed - available
    if unknown:
        raise ValueError(f"Unknown datasets requested: {sorted(unknown)}")

    cells = [c for c in expand_synthetic_cells(config) if c["dataset"] in allowed]
    cells.extend(c for c in expand_real_noise_cells(config) if c["dataset"] in allowed)

    filters = _parse_only_cells(only_cells)
    if filters:
        cells = [c for c in cells if _cell_matches_filters(c, filters)]
    if max_cells is not None:
        cells = cells[: max(0, int(max_cells))]
    return cells


def _concatenate_completed_cells(cells_dir: Path, output_dir: Path) -> Dict[str, pd.DataFrame]:
    done_dirs = sorted(p.parent for p in cells_dir.glob("*/DONE"))
    method_frames: List[pd.DataFrame] = []
    routing_frames: List[pd.DataFrame] = []
    budget_frames: List[pd.DataFrame] = []
    spearman_frames: List[pd.DataFrame] = []
    default_rows: List[Dict[str, Any]] = []

    for cdir in done_dirs:
        if (cdir / "method_metrics.parquet").exists():
            method_frames.append(pd.read_parquet(cdir / "method_metrics.parquet"))
        if (cdir / "routing.parquet").exists():
            routing_frames.append(pd.read_parquet(cdir / "routing.parquet"))
        if (cdir / "budget_curves.parquet").exists():
            budget_frames.append(pd.read_parquet(cdir / "budget_curves.parquet"))
        if (cdir / "spearman.parquet").exists():
            spearman_frames.append(pd.read_parquet(cdir / "spearman.parquet"))
        if (cdir / "default_row.json").exists():
            default_rows.append(json.loads((cdir / "default_row.json").read_text(encoding="utf-8"))["default_grid_row"])

    outputs: Dict[str, pd.DataFrame] = {}
    if method_frames:
        method_df = pd.concat(method_frames, ignore_index=True)
        atomic_write_csv(method_df, output_dir / "method_results.csv")
        outputs["method_results"] = method_df
    if routing_frames:
        routing_df = pd.concat(routing_frames, ignore_index=True)
        atomic_write_csv(routing_df, output_dir / "routing_results.csv")
        outputs["routing_results"] = routing_df
    if budget_frames:
        budget_df = pd.concat(budget_frames, ignore_index=True)
        atomic_write_csv(budget_df, output_dir / "budget_curves.csv")
        outputs["budget_curves"] = budget_df
    if spearman_frames:
        spearman_df = pd.concat(spearman_frames, ignore_index=True)
        atomic_write_csv(spearman_df, output_dir / "spearman.csv")
        outputs["spearman"] = spearman_df
    if default_rows:
        grid_df = pd.DataFrame(default_rows)
        atomic_write_csv(grid_df, output_dir / "grid_results.csv")
        outputs["grid_results"] = grid_df
    return outputs


def run_grid(
    config: Dict[str, Any],
    output_dir: str | Path,
    *,
    config_path: Optional[str | Path] = None,
    provider_override: Optional[str] = None,
    data_root: str | Path = "data",
    datasets: Optional[Sequence[str]] = None,
    only_cells: Optional[str] = None,
    max_cells: Optional[int] = None,
    cli_args: Optional[Dict[str, Any]] = None,
    cache_dir: str | Path | None = None,
) -> Dict[str, pd.DataFrame]:
    """Execute or resume a configured benchmark grid, persisting atomic per-cell outputs."""
    started_at = datetime.now(timezone.utc).isoformat()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cells_dir = out_path / "cells"
    resolved_cache_dir = resolve_embedding_cache_dir(out_path, cache_dir)
    cache_stats: Dict[str, Dict[str, int]] = {}

    cells = expand_cells(config, datasets=datasets, only_cells=only_cells, max_cells=max_cells)
    providers: Dict[str, Any] = {}
    n_completed = 0
    n_skipped = 0

    for cell in cells:
        cell_id = make_cell_id(cell)
        cell_dir = cells_dir / cell_id
        if cell_is_done(cell_dir):
            n_skipped += 1
            logging.getLogger(__name__).info("Resume skip cell %s", cell_id)
            continue
        ds_name = str(cell["dataset"])
        if ds_name not in providers:
            providers[ds_name] = make_provider(
                ds_name, config, provider_override=provider_override, data_root=Path(data_root)
            )
        result = run_cell(cell, config, providers[ds_name], resolved_cache_dir, cell_id=cell_id, cache_stats=cache_stats)
        write_cell_outputs(cell_dir, result)
        n_completed += 1
        logging.getLogger(__name__).info("Completed cell %s", cell_id)

    outputs = _concatenate_completed_cells(cells_dir, out_path)
    finished_at = datetime.now(timezone.utc).isoformat()
    write_run_manifest(
        out_path,
        config_path=Path(config_path) if config_path else None,
        config=config,
        cli_args=cli_args or {},
        started_at=started_at,
        finished_at=finished_at,
        n_cells_completed=n_completed,
        n_cells_skipped=n_skipped,
        cache_dir=resolved_cache_dir,
        cache_stats=cache_stats,
    )
    return outputs
