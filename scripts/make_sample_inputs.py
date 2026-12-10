"""Write the small files used for the live "audit your own file" part of the demo (demo plan P7).

  python scripts/make_sample_inputs.py            # demo/sample_inputs/

Reads the AG News copy already in the local Hugging Face cache (offline; it never downloads) and writes
the same 1,500 rows in two formats a user could bring: a CSV with `text` and `label` columns, and a
fastText-format text file (`__label__<name> <text>`). To give the audit something to find, a fixed 8% of the
labels are replaced with a different class (seeded, so the files are reproducible). The README next to the
files says so; the true labels are not written anywhere in them.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

N_ROWS = 1500
WRONG_FRACTION = 0.08
SEED = 42


def build(out_dir: Path, *, n_rows: int = N_ROWS, wrong_fraction: float = WRONG_FRACTION, seed: int = SEED, artifact=None) -> dict:
    """Write the two files; ``artifact`` lets tests pass a small stand-in instead of reading AG News."""
    if artifact is None:
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from datadoctor.io.loaders import load_ag_news

        artifact = load_ag_news(subsample_train=None, seed=seed)
    train = np.flatnonzero(artifact.train_mask)
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(train, size=min(n_rows, len(train)), replace=False))
    names = list(artifact.class_names)
    labels = np.asarray(artifact.true_labels)[pick].astype(int)
    wrong = rng.choice(len(pick), size=int(round(wrong_fraction * len(pick))), replace=False)
    shown = labels.copy()
    for i in wrong:
        shown[i] = (labels[i] + 1 + int(rng.integers(0, len(names) - 1))) % len(names)
    texts = [" ".join(str(artifact.raw_references[j]).split()) for j in pick]

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "ag_news_sample.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["text", "label"])
        for t, y in zip(texts, shown):
            w.writerow([t, names[int(y)]])
    txt_path = out_dir / "ag_news_sample_fasttext.txt"
    with txt_path.open("w", encoding="utf-8", newline="\n") as fh:
        for t, y in zip(texts, shown):
            fh.write(f"__label__{names[int(y)].replace(' ', '_')} {t}\n")
    return {"rows": int(len(pick)), "wrong_labels": int(len(wrong)), "csv": csv_path, "fasttext": txt_path}


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "demo" / "sample_inputs"))
    args = parser.parse_args(argv)
    info = build(Path(args.out))
    print(f"Wrote {info['rows']} rows ({info['wrong_labels']} deliberately wrong labels) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
