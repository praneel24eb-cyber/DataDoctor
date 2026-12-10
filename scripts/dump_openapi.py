"""Write frontend/openapi.json from the FastAPI app (the source of frontend/src/api/types.ts).

    python scripts/dump_openapi.py            # write the snapshot
    python scripts/dump_openapi.py --check    # exit 1 if the snapshot is out of date
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datadoctor.api.app import create_app  # noqa: E402

TARGET = ROOT / "frontend" / "openapi.json"


def current() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(runs_dir=Path(tmp) / "runs", demo_dir=Path(tmp) / "demo", reports_dir=Path(tmp) / "reports")
        return json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = current()
    if args.check:
        if not TARGET.exists() or json.loads(TARGET.read_text(encoding="utf-8")) != json.loads(text):
            print("frontend/openapi.json is out of date: run python scripts/dump_openapi.py", file=sys.stderr)
            return 1
        print("frontend/openapi.json is current.")
        return 0
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
