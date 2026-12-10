"""Start the DataDoctor API with the offline dev demo, for the Playwright end-to-end tests.

    python scripts/e2e_server.py --port 8765

Builds the synthetic dev demo into a temp folder, replaces the text embedder with a deterministic
offline stand-in (so a real upload -> audit works with no model download), hides every API key and
.env, and serves the built frontend. Nothing here uses real data or a live LLM.
"""

from __future__ import annotations

import argparse
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--keep", action="store_true", help="keep the temp folder")
    args = parser.parse_args()

    os.environ["DATADOCTOR_DOTENV"] = str(ROOT / "__no_such_dotenv__")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        os.environ.pop(key, None)

    import uvicorn

    from datadoctor import service
    from datadoctor.api.app import create_app

    import build_demo
    from make_frontend_fixtures import _hash_extract

    service.UMAP_MIN_ROWS = 10**9
    service._extract = _hash_extract
    service._sdk_installed = lambda module: False

    tmp = Path(tempfile.mkdtemp(prefix="dd_e2e_"))
    if not args.keep:
        atexit.register(lambda: shutil.rmtree(tmp, ignore_errors=True))
    build_demo.build_dev_demo(tmp / "demo", n_train=240, n_test=60, llm_cache_path=tmp / "demo_llm.db")
    app = create_app(runs_dir=tmp / "runs", demo_dir=tmp / "demo", reports_dir=tmp / "no_reports", cache_dir=tmp / "cache",
                     llm_cache_path=tmp / "llm.db")
    print(f"e2e server ready on http://127.0.0.1:{args.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
