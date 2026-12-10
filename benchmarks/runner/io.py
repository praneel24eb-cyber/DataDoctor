"""Atomic I/O, resume state, and run manifest writers for benchmark runs."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import sklearn
import torch
import transformers

from benchmarks.runner.cell import CellResult


def make_cell_id(cell: Dict[str, Any]) -> str:
    """Create a deterministic filesystem-safe identifier for one cell."""
    dataset = str(cell["dataset"])
    seed = int(cell["seed"])
    if "noise_type" in cell:
        nt = str(cell["noise_type"])
        nr = float(cell["noise_rate"])
        return f"{dataset}__{nt}__eta{nr:.2f}__seed{seed}"
    label_type = str(cell.get("label_type", "real"))
    return f"{dataset}__{label_type}__seed{seed}"


def atomic_write_bytes(data: bytes, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def atomic_write_json(obj: Any, path: Path) -> None:
    payload = json.dumps(obj, indent=2, default=str).encode("utf-8")
    atomic_write_bytes(payload, path)


def atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def cell_is_done(cell_dir: Path) -> bool:
    return (Path(cell_dir) / "DONE").exists()


def write_cell_outputs(cell_dir: Path, result: CellResult) -> None:
    """Write all per-cell artifacts atomically, writing ``DONE`` strictly last."""
    cell_dir = Path(cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(result.method_metrics, cell_dir / "method_metrics.parquet")
    atomic_write_parquet(result.spearman, cell_dir / "spearman.parquet")
    if result.routing is not None:
        atomic_write_parquet(result.routing, cell_dir / "routing.parquet")
    atomic_write_parquet(result.budget_curves, cell_dir / "budget_curves.parquet")
    atomic_write_json(result.cell_meta, cell_dir / "cell_meta.json")
    atomic_write_json({"default_grid_row": result.default_grid_row}, cell_dir / "default_row.json")
    atomic_write_bytes(b"ok\n", cell_dir / "DONE")


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return None


def _package_versions() -> Dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else platform.processor() or "CPU"
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "device": device,
        "device_name": device_name,
    }


def write_run_manifest(
    output_dir: Path,
    *,
    config_path: Optional[Path],
    config: Dict[str, Any],
    cli_args: Dict[str, Any],
    started_at: str,
    finished_at: str,
    n_cells_completed: int,
    n_cells_skipped: int,
    cache_dir: Optional[Path] = None,
    cache_stats: Optional[Dict[str, Dict[str, int]]] = None,
) -> Path:
    """Write ``run_manifest.json`` and append a timestamped snapshot to ``manifests/``."""
    output_dir = Path(output_dir)
    config_text = ""
    config_sha256 = ""
    if config_path is not None and Path(config_path).exists():
        raw_bytes = Path(config_path).read_bytes()
        config_text = raw_bytes.decode("utf-8")
        config_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    else:
        serialized = json.dumps(config, sort_keys=True).encode("utf-8")
        config_sha256 = hashlib.sha256(serialized).hexdigest()

    data_seeds = {
        ds_name: ds_cfg.get("data_seed", 42)
        for ds_name, ds_cfg in (config.get("datasets") or {}).items()
    }
    backbones = {
        ds_name: {k: v for k, v in ds_cfg.items() if str(k).startswith("backbone_")}
        for ds_name, ds_cfg in (config.get("datasets") or {}).items()
    }

    manifest = {
        "started_at": started_at,
        "finished_at": finished_at,
        "config_path": str(config_path) if config_path else None,
        "config_sha256": config_sha256,
        "config": config,
        "config_raw": config_text,
        "git_commit": _git_commit(),
        "versions": _package_versions(),
        "data_seeds": data_seeds,
        "backbones": backbones,
        "cli_args": cli_args,
        "argv": list(sys.argv),
        "n_cells_completed_this_run": int(n_cells_completed),
        "n_cells_skipped_resume": int(n_cells_skipped),
        "embedding_cache_dir": str(cache_dir.resolve()) if cache_dir is not None else None,
        "embedding_cache_stats": cache_stats or {},
    }

    manifests_dir = output_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(manifests_dir.glob("run_*.json"))
    next_idx = len(existing) + 1
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    atomic_write_json(manifest, manifests_dir / f"run_{next_idx:04d}_{stamp}.json")

    latest_path = output_dir / "run_manifest.json"
    atomic_write_json(manifest, latest_path)
    return latest_path
