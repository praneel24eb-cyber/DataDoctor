"""Build the DataDoctor demo run directories (demo plan P7).

  python scripts/build_demo.py --source synthetic      # demo/dev_synthetic (development data)

The synthetic development demo uses the research smoke provider's class-structured
embeddings, readable generated texts and the package's asymmetric noise injector,
then runs the normal service pipeline in Benchmark mode with the mock LLM. It is
never presented as AG News: every page shows a "Development data (synthetic)" banner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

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
                       cache_dir: Optional[Path] = None):
    """A small Benchmark-mode text artifact with known asymmetric label noise, duplicates and leakage."""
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


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["synthetic"], required=True)
    parser.add_argument("--out", default=str(ROOT / "demo"), help="Demo folder (default: demo/).")
    args = parser.parse_args(argv)
    path = build_dev_demo(Path(args.out))
    print(f"Built {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
