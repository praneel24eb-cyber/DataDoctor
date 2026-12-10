"""Tabular mode for the demo/service layer: turn feature columns into the two audit representations.

Backbone A is the standardised feature matrix (median-imputed, scaled numerics plus one-hot categoricals).
Backbone B is a different view of the same rows: a quantile (rank) transform of the numerics plus the same
categoricals, projected with PCA. The detectors, fusion and router then run unchanged on A and B.
Rows are also serialised as ``col: value`` lines so the LLM judge, the Inspector and the duplicate scan
have text to work with.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROW_TEXT_COL = "__dd_row_text__"
MAX_LEVELS = 20            # one-hot levels kept per categorical column (the rest share an "other" level)
MAX_CARDINALITY = 50       # categorical columns with more distinct values are dropped
MAX_ROW_TEXT_CHARS = 600
MAX_VALUE_CHARS = 60
MAX_PCA_COMPONENTS = 16
CLIP = 5.0


@dataclass
class TabularFeatures:
    matrix_a: np.ndarray
    matrix_b: np.ndarray
    numeric_cols: List[str]
    categorical_cols: List[str]
    dropped: Dict[str, str]
    notes: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        return {
            "numeric_cols": self.numeric_cols,
            "categorical_cols": self.categorical_cols,
            "dropped": self.dropped,
            "dim_a": int(self.matrix_a.shape[1]),
            "dim_b": int(self.matrix_b.shape[1]),
            "notes": self.notes,
        }


def split_feature_types(df: pd.DataFrame, cols: Sequence[str]) -> Tuple[List[str], List[str], Dict[str, str], List[str]]:
    """Numeric vs categorical columns; constant and high-cardinality columns are dropped with a note."""
    numeric: List[str] = []
    categorical: List[str] = []
    dropped: Dict[str, str] = {}
    notes: List[str] = []
    for c in cols:
        s = df[c]
        nunique = int(s.dropna().nunique())
        if nunique <= 1:
            dropped[c] = "constant (no information)"
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            numeric.append(c)
        elif nunique > MAX_CARDINALITY:
            dropped[c] = f"{nunique} distinct values (more than {MAX_CARDINALITY}): too many categories to one-hot"
        else:
            categorical.append(c)
    for c, why in dropped.items():
        notes.append(f"Dropped column '{c}': {why}.")
    return numeric, categorical, dropped, notes


def serialise_rows(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    """One ``col: value`` line per feature, long values and long rows truncated; missing values are skipped."""

    def one(row: pd.Series) -> str:
        parts = []
        for c in cols:
            v = row[c]
            if v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and not v.strip()):
                continue
            text = f"{v:.6g}" if isinstance(v, (float, np.floating)) else str(v).strip()
            if len(text) > MAX_VALUE_CHARS:
                text = text[: MAX_VALUE_CHARS - 1] + "…"
            parts.append(f"{c}: {text}")
        out = "\n".join(parts)
        return out if len(out) <= MAX_ROW_TEXT_CHARS else out[: MAX_ROW_TEXT_CHARS - 1] + "…"

    return df.apply(one, axis=1)


def _one_hot(df: pd.DataFrame, cols: Sequence[str], fit_mask: np.ndarray) -> np.ndarray:
    blocks = []
    for c in cols:
        values = df[c].astype(object).where(df[c].notna(), "__missing__").astype(str)
        levels = values[fit_mask].value_counts().index[:MAX_LEVELS].tolist()
        mapped = values.where(values.isin(levels), "__other__")
        for level in levels + ["__other__"]:
            blocks.append((mapped == level).to_numpy(dtype=np.float32))
    return np.column_stack(blocks) if blocks else np.zeros((len(df), 0), dtype=np.float32)


def build_features(df: pd.DataFrame, cols: Sequence[str], fit_mask: Optional[np.ndarray] = None, seed: int = 42) -> TabularFeatures:
    """Matrices A and B for the rows of ``df`` (fitted on ``fit_mask`` rows, default all)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import QuantileTransformer, StandardScaler

    n = len(df)
    fit = np.ones(n, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    if fit.sum() < 2:
        fit = np.ones(n, dtype=bool)
    numeric, categorical, dropped, notes = split_feature_types(df, cols)
    if not numeric and not categorical:
        raise ValueError("No usable feature columns are left: every selected column is constant or has too many categories.")
    cats = _one_hot(df, categorical, fit)
    cats = cats[:, cats.std(axis=0) > 0] if cats.shape[1] else cats  # an empty "other" level carries nothing
    if numeric:
        raw = df[numeric].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        medians = np.nanmedian(np.where(fit[:, None], raw, np.nan), axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)
        filled = np.where(np.isnan(raw), medians, raw)
        scaled = np.clip(StandardScaler().fit(filled[fit]).transform(filled), -CLIP, CLIP)
        quant = QuantileTransformer(
            n_quantiles=int(max(2, min(200, fit.sum()))), output_distribution="normal", random_state=seed
        ).fit(filled[fit]).transform(filled)
        quant = np.clip(quant, -CLIP, CLIP)
    else:
        scaled = quant = np.zeros((n, 0))
    a = np.hstack([scaled, cats]).astype(np.float32)
    b_in = np.hstack([quant, cats]).astype(np.float32)
    rank = int(np.linalg.matrix_rank(b_in[fit] - b_in[fit].mean(axis=0))) if b_in.size else 1
    n_comp = int(max(1, min(MAX_PCA_COMPONENTS, b_in.shape[1], max(1, fit.sum() - 1), rank)))
    b = PCA(n_components=n_comp, random_state=seed).fit(b_in[fit]).transform(b_in).astype(np.float32)
    if numeric and notes is not None:
        notes.append(f"Numeric columns ({len(numeric)}) are median-imputed and standardised; "
                     f"{len(categorical)} categorical column(s) are one-hot encoded (up to {MAX_LEVELS} levels each).")
    notes.append(f"Backbone A: the standardised feature matrix ({a.shape[1]} columns). "
                 f"Backbone B: a quantile transform plus PCA ({b.shape[1]} components).")
    return TabularFeatures(a, b, numeric, categorical, dropped, notes)


def l2_normalise(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.where(norms == 0, 1.0, norms)).astype(np.float32)
