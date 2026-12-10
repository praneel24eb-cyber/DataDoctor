"""Build the DataDoctor demo run directories (demo plan P7).

  python scripts/build_demo.py --source synthetic      # demo/dev_synthetic (development data)
  python scripts/build_demo.py --source ag_news --cache-dir .cache/embeddings [--llm-provider mock|groq --confirm-live]
  python scripts/build_demo.py --verify                # rebuild from the caches and compare with the committed demo

The synthetic development demo uses the research smoke provider's class-structured
embeddings, readable generated texts and the package's asymmetric noise injector,
then runs the normal service pipeline in Benchmark mode with the mock LLM. It is
never presented as AG News: every page shows a "Development data (synthetic)" banner.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datadoctor import service  # noqa: E402
from datadoctor.noise.injectors import inject_noise_into_artifact  # noqa: E402

DEV_DEMO_NAME = "dev_synthetic"
DEV_CLASSES = ("finance", "health", "sport", "travel")
DEV_WORDS = {
    "finance": "bank shares profit market investor loan budget earnings bond inflation dividend revenue".split(),
    "health": "doctor patient vaccine clinic therapy nurse diet hospital symptom trial medicine fitness".split(),
    "sport": "match goal coach league season striker tournament referee stadium medal training final".split(),
    "travel": "flight hotel beach passport museum tour island airline luggage resort itinerary train".split(),
}
FILLER = "the a new report says this week after many people local plan".split()


def _dev_texts(labels: np.ndarray, seed: int) -> list:
    rng = np.random.default_rng(seed)
    texts = []
    for i, y in enumerate(labels):
        topic = DEV_WORDS[DEV_CLASSES[int(y)]]
        words = list(rng.choice(topic, size=int(rng.integers(7, 11)))) + list(rng.choice(FILLER, size=int(rng.integers(3, 6))))
        rng.shuffle(words)
        texts.append(" ".join(words).capitalize() + f" (item {i}).")
    return texts


def build_dev_artifact(*, n_train: int = 600, n_test: int = 150, noise_rate: float = 0.20, seed: int = 42, overlap: float = 0.45,
                       cache_dir: Optional[Path] = None, inject: bool = True):
    """A small Benchmark-mode text artifact with known asymmetric label noise, duplicates and leakage.

    ``inject=False`` leaves the given labels equal to the true ones (used by tests that stand in for a clean source).
    """
    from benchmarks.runner.providers import SyntheticProvider

    from datadoctor.extractors.cache import compute_sha1_hash

    cfg = {"subsample_train": n_train, "n_test": n_test, "n_classes": len(DEV_CLASSES), "dim": 32,
           "overlap_sigma": overlap, "data_seed": seed}
    cache_dir = Path(cache_dir) if cache_dir is not None else Path(tempfile.mkdtemp(prefix="dd_devdemo_"))
    artifact = SyntheticProvider(DEV_DEMO_NAME, cfg).load({"seed": seed}, cache_dir)
    artifact.class_names = list(DEV_CLASSES)
    texts = _dev_texts(artifact.true_labels, seed)
    # A few deliberate hygiene issues: exact duplicates inside train and train/test leakage.
    train_idx = np.flatnonzero(artifact.train_mask)
    test_idx = np.flatnonzero(artifact.test_mask)
    for src, dst in ((train_idx[3], train_idx[40]), (train_idx[5], train_idx[77]), (train_idx[9], train_idx[120])):
        texts[dst] = texts[src]
        artifact.true_labels[dst] = artifact.true_labels[src]
        artifact.given_labels[dst] = artifact.given_labels[src]
        for role in artifact.embeddings:
            artifact.embeddings[role][dst] = artifact.embeddings[role][src]
    for src, dst in ((train_idx[11], test_idx[2]), (train_idx[13], test_idx[6])):
        texts[dst] = texts[src]
        artifact.true_labels[dst] = artifact.true_labels[src]
        artifact.given_labels[dst] = artifact.given_labels[src]
        for role in artifact.embeddings:
            artifact.embeddings[role][dst] = artifact.embeddings[role][src]
    artifact.raw_references = texts
    artifact.sha1_hashes = np.array([compute_sha1_hash(t) for t in texts], dtype="<U40")
    artifact.dataset_name = DEV_DEMO_NAME
    if inject:
        inject_noise_into_artifact(artifact, "asymmetric", float(noise_rate), seed=seed)
    artifact.validate("loaded")
    return artifact


def build_dev_demo(out_root: Path, *, name: str = DEV_DEMO_NAME, n_train: int = 600, n_test: int = 150,
                   noise_rate: float = 0.20, seed: int = 42, llm_cache_path: Optional[Path] = None) -> Path:
    """Build ``out_root/<name>/`` as a normal run directory, replacing any previous build."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    target = out_root / name
    if target.exists():
        shutil.rmtree(target)
    artifact = build_dev_artifact(n_train=n_train, n_test=n_test, noise_rate=noise_rate, seed=seed)
    settings = service.AuditSettings(mode="benchmark", llm_provider="mock", backbone_a="synthetic_a", backbone_b="synthetic_b",
                                     seed=seed)
    tmp_llm = None
    if llm_cache_path is None:
        tmp_llm = Path(tempfile.mkdtemp(prefix="dd_devdemo_llm_")) / "llm.db"
    noise = dict(artifact.meta.get("noise_injection", {}))
    result = service.run_audit_artifact(
        artifact,
        settings,
        run_id=name,
        input_info={
            "file_name": "synthetic development data",
            "format": "synthetic",
            "sha256": hashlib.sha256(json.dumps([n_train, n_test, noise_rate, seed]).encode()).hexdigest(),
            "details": {"dev_data": True},
        },
        warnings=["Development data (synthetic): generated texts with injected asymmetric label noise. Not AG News."],
        runs_dir=out_root,
        llm_cache_path=llm_cache_path or tmp_llm,
    )
    run = json.loads((target / "run.json").read_text(encoding="utf-8"))
    run["demo"] = {
        "name": name,
        "dev_data": True,
        "banner": "Development data (synthetic)",
        "title": "Development demo (synthetic data)",
        "noise": {"type": "asymmetric", "rate": float(noise_rate), "seed": seed,
                  "empirical_rate": float(noise.get("empirical_noise_rate", float(np.mean(artifact.is_noisy))))},
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    (target / "run.json").write_text(json.dumps(run, indent=2, default=str), encoding="utf-8")
    if tmp_llm is not None:
        shutil.rmtree(tmp_llm.parent, ignore_errors=True)
    return result.run_dir


AG_NAME = "ag_news_asym20_seed42"
AG_NOISE_RATE = 0.20
AG_SEED = 42
GRID_CONFIG = ROOT / "configs" / "grid.yaml"
DEFAULT_EMB_CACHE = ROOT / ".cache" / "embeddings"
DEFAULT_LLM_CACHE = ROOT / ".cache" / "llm" / "demo_llm.sqlite"
MANIFEST_NAME = "MANIFEST.json"
LIVE_PROVIDERS = ("groq", "gemini")
COORD_TOLERANCE = 1e-4  # coordinates are float32 map positions; everything else must match exactly


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _git(*args: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def ag_news_provider(config_path: Path = GRID_CONFIG):
    """The research runner's AG News provider and its dataset settings (the same ones the benchmark used)."""
    import yaml

    from benchmarks.runner.providers import AGNewsProvider

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))["datasets"]["ag_news"]
    return AGNewsProvider(cfg), dict(cfg)


def _dir_size(path: Path) -> int:
    return int(sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()))


def build_ag_news_demo(
    out_root: Path,
    *,
    cache_dir: Path = DEFAULT_EMB_CACHE,
    llm_provider: str = "mock",
    confirm_live: bool = False,
    llm_cache_path: Path = DEFAULT_LLM_CACHE,
    provider: Any = None,
    dataset_cfg: Optional[Dict[str, Any]] = None,
    name: str = AG_NAME,
    noise_rate: float = AG_NOISE_RATE,
    seed: int = AG_SEED,
    write_manifest: bool = True,
) -> Path:
    """Build the single demo cell (AG News, 20% asymmetric noise, seed 42) through the service layer, Benchmark mode.

    Live LLM calls happen only with ``llm_provider`` groq/gemini AND ``confirm_live=True``; every answer goes into
    ``llm_cache_path`` so ``--verify`` can replay the build without a network. ``provider`` lets tests stand in for AG News.
    """
    if llm_provider not in ("mock", *LIVE_PROVIDERS):
        raise SystemExit(f"Unknown --llm-provider {llm_provider!r}: use mock, groq or gemini.")
    if llm_provider in LIVE_PROVIDERS and not confirm_live:
        raise SystemExit(f"{llm_provider} makes paid live calls: add --confirm-live to allow them (or use --llm-provider mock).")
    out_root, cache_dir, llm_cache_path = Path(out_root), Path(cache_dir), Path(llm_cache_path)
    if provider is None:
        provider, dataset_cfg = ag_news_provider()
    dataset_cfg = dict(dataset_cfg or {})
    out_root.mkdir(parents=True, exist_ok=True)
    llm_cache_path.parent.mkdir(parents=True, exist_ok=True)
    target = out_root / name
    if target.exists():
        shutil.rmtree(target)

    artifact = provider.load({"noise_type": "asymmetric", "seed": seed}, cache_dir)
    inject_noise_into_artifact(artifact, "asymmetric", float(noise_rate), seed=seed)
    artifact.validate("loaded")
    settings = service.AuditSettings(
        mode="benchmark", llm_provider=llm_provider, seed=seed,
        backbone_a=str(dataset_cfg.get("backbone_A", "minilm_l6")), backbone_b=str(dataset_cfg.get("backbone_B", "bge_small")),
    )
    noise = dict(artifact.meta.get("noise_injection", {}))
    n_train = int(np.sum(artifact.train_mask))
    title = f"AG News demo ({n_train:,} training samples, {round(noise_rate * 100)}% injected label errors)"
    result = service.run_audit_artifact(
        artifact, settings, run_id=name,
        input_info={
            "file_name": "AG News",
            "format": "ag_news",
            "sha256": hashlib.sha256(json.dumps([name, dataset_cfg, noise_rate, seed], sort_keys=True, default=str).encode()).hexdigest(),
            "details": {"source": "ag_news", "dev_data": False},
        },
        warnings=[], runs_dir=out_root, llm_cache_path=llm_cache_path, confirm_live=confirm_live,
    )
    run_dir = Path(result.run_dir)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    built_at = datetime.now(timezone.utc).isoformat()
    run["demo"] = {
        "name": name, "dev_data": False, "banner": None, "title": title,
        "noise": {"type": "asymmetric", "rate": float(noise_rate), "seed": seed,
                  "empirical_rate": float(noise.get("empirical_noise_rate", float(np.mean(artifact.is_noisy))))},
        "llm_source": "live" if llm_provider in LIVE_PROVIDERS else "mock",
        "built_at": built_at,
    }
    (run_dir / "run.json").write_text(json.dumps(run, indent=2, default=str), encoding="utf-8")
    if write_manifest:
        cache_names: Dict[str, Optional[str]] = {}
        try:
            from benchmarks.runner.providers import _content_cache_path

            for role, key in (("A", "backbone_a"), ("B", "backbone_b")):
                cache_names[role] = Path(_content_cache_path(artifact, getattr(settings, key), cache_dir)).name
        except Exception:  # a stand-in provider has no embedding cache; the digests below still identify the arrays
            pass
        manifest = {
            "schema": 1,
            "name": name,
            "built_at": built_at,
            "code": {"commit": _git("rev-parse", "HEAD"), "uncommitted_changes": bool(_git("status", "--porcelain", "--untracked-files=no"))},
            "source": {"dataset": "ag_news", "config": "configs/grid.yaml", "dataset_settings": dataset_cfg, "n_rows": int(run["n_rows"]),
                       "n_train": int(run["n_train"]), "n_test": int(run["n_test"])},
            "noise": run["demo"]["noise"],
            "settings": run["settings"],
            "backbones": run.get("backbones"),
            "embedding_cache": {"files": cache_names, "sha256": {r: _sha256_array(artifact.embeddings[r]) for r in ("A", "B") if r in artifact.embeddings}},
            "llm": {"provider": llm_provider, "source": run["demo"]["llm_source"], "usage": (run.get("llm_judge") or {}).get("usage")},
            "bucket_counts": run["bucket_counts"],
            "files": {f: _sha256_file(run_dir / f) for f in ("scores.parquet", "neighbours.parquet", "coords.parquet") if (run_dir / f).exists()},
            "versions": run.get("versions"),
            "size_bytes": _dir_size(run_dir),
        }
        (out_root / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return run_dir


@contextlib.contextmanager
def _llm_cache_only() -> Iterator[None]:
    """For ``--verify``: every LLM answer must come from the cache. Any attempt at a live call fails instead of being sent."""
    from datadoctor.router import llm_judge

    def _refuse(*_a: Any, **_k: Any):
        raise RuntimeError("an LLM answer was missing from the cache; nothing was sent")

    saved = (llm_judge._live_completion, service.llm_provider_status, service._load_provider_key)
    llm_judge._live_completion = _refuse
    service.llm_provider_status = lambda provider=None: {"provider": provider, "available": True, "reason": ""}
    service._load_provider_key = lambda provider: None
    try:
        yield
    finally:
        llm_judge._live_completion, service.llm_provider_status, service._load_provider_key = saved


def verify_demo(
    demo_root: Path,
    *,
    cache_dir: Path = DEFAULT_EMB_CACHE,
    llm_cache_path: Path = DEFAULT_LLM_CACHE,
    provider: Any = None,
    dataset_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Rebuild the demo from the cached embeddings and cached LLM answers into a temp dir and compare it with ``demo_root``.

    Exact: scores.parquet, neighbours.parquet, bucket counts. Coordinates: within ``COORD_TOLERANCE``.
    """
    import pandas as pd

    demo_root = Path(demo_root)
    manifest_path = demo_root / MANIFEST_NAME
    if not manifest_path.exists():
        raise SystemExit(f"{manifest_path} not found: build the demo first (--source ag_news).")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    name = manifest["name"]
    llm_provider = manifest["settings"]["llm_provider"]
    committed = demo_root / name
    if llm_provider in LIVE_PROVIDERS and not Path(llm_cache_path).exists():
        raise SystemExit(f"The demo used live {llm_provider} answers but the LLM cache {llm_cache_path} is missing, so it cannot be replayed.")

    checks: list = []

    def record(label: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": label, "ok": bool(ok), "detail": detail})

    with tempfile.TemporaryDirectory(prefix="dd_verify_") as tmp:
        tmp_path = Path(tmp)
        replay_cache = tmp_path / "llm_replay.sqlite"
        if Path(llm_cache_path).exists():
            shutil.copy2(llm_cache_path, replay_cache)  # the replay can never change the real cache
        with _llm_cache_only():
            rebuilt = build_ag_news_demo(
                tmp_path / "demo", cache_dir=Path(cache_dir), llm_provider=llm_provider, confirm_live=True,
                llm_cache_path=replay_cache, provider=provider, dataset_cfg=dataset_cfg, name=name,
                noise_rate=float(manifest["noise"]["rate"]), seed=int(manifest["noise"]["seed"]), write_manifest=False,
            )
        for fname in ("scores.parquet", "neighbours.parquet"):
            try:
                pd.testing.assert_frame_equal(pd.read_parquet(committed / fname), pd.read_parquet(rebuilt / fname), check_exact=True)
                record(f"{fname} identical", True)
            except AssertionError as exc:
                record(f"{fname} identical", False, str(exc).splitlines()[0][:200])
        old_run = json.loads((committed / "run.json").read_text(encoding="utf-8"))
        new_run = json.loads((rebuilt / "run.json").read_text(encoding="utf-8"))
        record("bucket counts identical", old_run["bucket_counts"] == new_run["bucket_counts"], f"{old_run['bucket_counts']} vs {new_run['bucket_counts']}")
        old_c, new_c = pd.read_parquet(committed / "coords.parquet"), pd.read_parquet(rebuilt / "coords.parquet")
        num = [c for c in old_c.columns if pd.api.types.is_float_dtype(old_c[c])]
        same_shape = old_c.shape == new_c.shape and list(old_c.columns) == list(new_c.columns)
        worst = float(max((np.abs(old_c[c].to_numpy(dtype=float) - new_c[c].to_numpy(dtype=float)).max() for c in num), default=0.0)) if same_shape else float("inf")
        record(f"coordinates within {COORD_TOLERANCE:g}", same_shape and worst <= COORD_TOLERANCE, f"largest difference {worst:.2e}")
    return {"ok": all(c["ok"] for c in checks), "checks": checks, "name": name}


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["synthetic", "ag_news"], help="synthetic = development demo; ag_news = the real demo cell")
    parser.add_argument("--verify", action="store_true", help="rebuild from the caches and compare with the committed demo")
    parser.add_argument("--out", default=str(ROOT / "demo"), help="Demo folder (default: demo/).")
    parser.add_argument("--cache-dir", default=str(DEFAULT_EMB_CACHE), help="Embedding cache (default: .cache/embeddings).")
    parser.add_argument("--llm-cache", default=str(DEFAULT_LLM_CACHE), help="LLM answer cache (default: .cache/llm/demo_llm.sqlite).")
    parser.add_argument("--llm-provider", choices=["mock", "groq", "gemini"], default="mock")
    parser.add_argument("--confirm-live", action="store_true", help="Allow paid live LLM calls (needed for groq/gemini).")
    args = parser.parse_args(argv)
    if args.verify:
        result = verify_demo(Path(args.out), cache_dir=Path(args.cache_dir), llm_cache_path=Path(args.llm_cache))
        for c in result["checks"]:
            print(f"  [{'ok' if c['ok'] else 'FAIL'}] {c['check']}" + (f"  ({c['detail']})" if c["detail"] and not c["ok"] else ""))
        print("Verified: the demo rebuilds identically." if result["ok"] else "NOT verified: the rebuild differs from the committed demo.")
        return 0 if result["ok"] else 1
    if args.source is None:
        parser.error("choose --source synthetic|ag_news, or --verify")
    if args.source == "synthetic":
        path = build_dev_demo(Path(args.out))
    else:
        path = build_ag_news_demo(Path(args.out), cache_dir=Path(args.cache_dir), llm_provider=args.llm_provider,
                                  confirm_live=args.confirm_live, llm_cache_path=Path(args.llm_cache))
    print(f"Built {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
