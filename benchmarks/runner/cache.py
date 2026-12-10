"""Shared embedding-cache path and accounting helpers."""

from __future__ import annotations

import logging
import os
from pathlib import Path
def resolve_embedding_cache_dir(
    output_dir: str | Path,
    cache_dir: str | Path | None = None,
) -> Path:
    """Resolve the shared cache path, including the legacy output-local fallback."""
    if cache_dir is not None:
        resolved = Path(cache_dir).expanduser()
    elif os.environ.get("DATADOCTOR_CACHE_DIR"):
        resolved = Path(os.environ["DATADOCTOR_CACHE_DIR"]).expanduser()
    else:
        legacy = Path(output_dir) / ".embedding_cache"
        if legacy.is_dir():
            logging.getLogger(__name__).warning(
                "Using deprecated output-local embedding cache %s; pass --cache-dir or set DATADOCTOR_CACHE_DIR.",
                legacy,
            )
            resolved = legacy
        else:
            resolved = Path(__file__).resolve().parents[2] / ".cache" / "embeddings"
    resolved = resolved.resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


