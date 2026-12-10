"""P7: demo package (build_demo.py, MANIFEST, --verify, `datadoctor demo`, sample inputs, offline guarantee).

AG News itself is never loaded or downloaded here: a stand-in provider returns the small synthetic artifact
(clean labels) through the same code path, so the AG News builder, the manifest and --verify are tested offline.
No live LLM call is ever made: the "live" path is tested with a fake completion function.
"""

from __future__ import annotations

import ast
import json
import re
import socket
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List

import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from conftest import HashExtractor  # noqa: E402
from datadoctor import cli, service  # noqa: E402
from datadoctor.api.app import STATIC_DIR, create_app  # noqa: E402
from datadoctor.router import llm_judge  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_demo  # noqa: E402

DATASET_CFG = {"backbone_A": "synthetic_a", "backbone_B": "synthetic_b", "subsample_train": 240, "data_seed": 42}


class StubAGNews:
    """Stands in for the AG News provider: the same load() contract, a small clean synthetic artifact."""

    def load(self, cell: Dict[str, Any], cache_dir: Path) -> Any:
        return build_demo.build_dev_artifact(n_train=240, n_test=60, seed=int(cell.get("seed", 42)), inject=False)


@pytest.fixture(autouse=True)
def _small_offline_build(monkeypatch):
    monkeypatch.setattr(service, "UMAP_MIN_ROWS", 10**9)  # PCA map: fast and deterministic
    monkeypatch.setattr(service, "_extract", HashExtractor())


def _build(root: Path, *, provider: str = "mock", confirm: bool = False, llm_cache: Path | None = None, manifest: bool = True) -> Path:
    return build_demo.build_ag_news_demo(
        root / "demo", cache_dir=root / "emb", llm_provider=provider, confirm_live=confirm,
        llm_cache_path=llm_cache or root / "llm.sqlite", provider=StubAGNews(), dataset_cfg=DATASET_CFG, write_manifest=manifest,
    )


@pytest.fixture(scope="module")
def mock_build(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("p7")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(service, "UMAP_MIN_ROWS", 10**9)
        mp.setattr(service, "_extract", HashExtractor())
        _build(root)
    return root


# ---------------------------------------------------------------------------
# builder and manifest
# ---------------------------------------------------------------------------


def test_ag_news_builder_writes_a_normal_benchmark_run_and_a_manifest(mock_build):
    demo = mock_build / "demo"
    run_dir = demo / build_demo.AG_NAME
    assert service.run_is_complete(run_dir)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["mode"] == "benchmark" and run["has_ground_truth"] is True
    assert run["demo"]["dev_data"] is False and run["demo"]["banner"] is None
    assert run["demo"]["llm_source"] == "mock"
    assert "synthetic" not in json.dumps(run["demo"]["title"]).lower()
    manifest = json.loads((demo / "MANIFEST.json").read_text(encoding="utf-8"))
    for key in ("code", "settings", "embedding_cache", "llm", "built_at", "bucket_counts", "files", "noise", "versions"):
        assert key in manifest, key
    assert manifest["name"] == build_demo.AG_NAME
    assert manifest["noise"] == {"type": "asymmetric", "rate": 0.2, "seed": 42, "empirical_rate": pytest.approx(run["demo"]["noise"]["empirical_rate"])}
    assert manifest["llm"]["source"] == "mock"
    assert set(manifest["files"]) == {"scores.parquet", "neighbours.parquet", "coords.parquet"}
    assert set(manifest["embedding_cache"]["sha256"]) == {"A", "B"}
    assert manifest["bucket_counts"] == run["bucket_counts"]


def test_live_provider_is_refused_without_confirmation(tmp_path):
    with pytest.raises(SystemExit) as exc:
        build_demo.build_ag_news_demo(tmp_path / "demo", llm_provider="groq", provider=StubAGNews(), dataset_cfg=DATASET_CFG)
    assert "--confirm-live" in str(exc.value)
    assert not (tmp_path / "demo").exists() or not any((tmp_path / "demo").iterdir())


# ---------------------------------------------------------------------------
# --verify
# ---------------------------------------------------------------------------


def test_verify_passes_on_an_untouched_demo(mock_build):
    result = build_demo.verify_demo(mock_build / "demo", cache_dir=mock_build / "emb", llm_cache_path=mock_build / "llm.sqlite",
                                    provider=StubAGNews(), dataset_cfg=DATASET_CFG)
    assert result["ok"], result["checks"]
    assert {c["check"] for c in result["checks"]} >= {"scores.parquet identical", "neighbours.parquet identical", "bucket counts identical"}


def test_verify_fails_when_a_score_is_changed(mock_build, tmp_path):
    import shutil

    copy = tmp_path / "demo"
    shutil.copytree(mock_build / "demo", copy)
    path = copy / build_demo.AG_NAME / "scores.parquet"
    df = pd.read_parquet(path)
    col = next(c for c in df.columns if pd.api.types.is_float_dtype(df[c]))
    df.loc[df.index[0], col] = float(df[col].iloc[0]) + 0.25
    df.to_parquet(path)
    result = build_demo.verify_demo(copy, cache_dir=mock_build / "emb", llm_cache_path=mock_build / "llm.sqlite",
                                    provider=StubAGNews(), dataset_cfg=DATASET_CFG)
    assert not result["ok"]
    assert [c["check"] for c in result["checks"] if not c["ok"]] == ["scores.parquet identical"]


def test_verify_replays_live_answers_from_the_cache_and_never_calls_out(tmp_path, monkeypatch):
    """Build with a (fake) live provider, then verify with the live function made to explode: only the cache may answer."""
    calls: List[str] = []

    def fake_live(provider, model_id, prompt, temperature=0.0, **kwargs):
        calls.append(provider)
        return json.dumps({"label": "finance", "confidence": 0.9, "rationale": "fake"}), 10, 5

    monkeypatch.setattr(llm_judge, "_live_completion", fake_live)
    monkeypatch.setattr(service, "llm_provider_status", lambda provider=None: {"provider": provider, "available": True, "reason": ""})
    monkeypatch.setattr(service, "_load_provider_key", lambda provider: None)
    _build(tmp_path, provider="groq", confirm=True)
    assert calls, "the build should have asked the (fake) live provider at least once"
    manifest = json.loads((tmp_path / "demo" / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["llm"]["source"] == "live" and manifest["llm"]["usage"]["calls"] == len(calls)

    before = len(calls)
    result = build_demo.verify_demo(tmp_path / "demo", cache_dir=tmp_path / "emb", llm_cache_path=tmp_path / "llm.sqlite",
                                    provider=StubAGNews(), dataset_cfg=DATASET_CFG)
    assert result["ok"], result["checks"]
    assert len(calls) == before  # nothing was sent during the replay


def test_verify_needs_the_llm_cache_for_a_live_demo(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_judge, "_live_completion", lambda *a, **k: (json.dumps({"label": "sport", "confidence": 0.9, "rationale": "x"}), 1, 1))
    monkeypatch.setattr(service, "llm_provider_status", lambda provider=None: {"provider": provider, "available": True, "reason": ""})
    monkeypatch.setattr(service, "_load_provider_key", lambda provider: None)
    _build(tmp_path, provider="groq", confirm=True)
    with pytest.raises(SystemExit) as exc:
        build_demo.verify_demo(tmp_path / "demo", cache_dir=tmp_path / "emb", llm_cache_path=tmp_path / "missing.sqlite",
                               provider=StubAGNews(), dataset_cfg=DATASET_CFG)
    assert "cache" in str(exc.value).lower()


# ---------------------------------------------------------------------------
# `datadoctor demo`
# ---------------------------------------------------------------------------


def test_demo_prefers_the_ag_news_demo_then_the_dev_demo(mock_build, tmp_path, monkeypatch):
    import shutil

    built = mock_build / "demo" / build_demo.AG_NAME
    only_ag = tmp_path / "only_ag"
    shutil.copytree(built, only_ag / build_demo.AG_NAME)
    assert cli._ensure_demo(only_ag) == build_demo.AG_NAME

    both = tmp_path / "both"
    shutil.copytree(built, both / build_demo.AG_NAME)
    shutil.copytree(built, both / "dev_synthetic")
    assert cli._ensure_demo(both) == build_demo.AG_NAME

    only_dev = tmp_path / "only_dev"
    shutil.copytree(built, only_dev / "dev_synthetic")
    assert cli._ensure_demo(only_dev) == "dev_synthetic"

    # Nothing there: the development demo is built (stubbed here; the real build is covered by test_p6a_api).
    empty = tmp_path / "empty"
    made: List[Path] = []
    monkeypatch.setattr(cli, "_load_demo_builder", lambda: type("B", (), {"build_dev_demo": staticmethod(lambda root, **k: made.append(Path(root)))}))
    assert cli._ensure_demo(empty) == "dev_synthetic"
    assert made == [empty]


def test_demo_command_starts_the_server_on_the_demo_folder(mock_build, monkeypatch):
    from typer.testing import CliRunner

    seen: Dict[str, Any] = {}
    monkeypatch.setattr(cli, "serve", lambda **kw: seen.update(kw))
    result = CliRunner().invoke(cli.app, ["demo", "--demo-dir", str(mock_build / "demo"), "--no-browser", "--port", "8123"])
    assert result.exit_code == 0, result.output
    assert seen["demo_dir"] == str(mock_build / "demo") and seen["port"] == 8123 and seen["no_browser"] is True
    assert "AG News demo" in result.output


# ---------------------------------------------------------------------------
# sample inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["ag_news_sample.csv", "ag_news_sample_fasttext.txt"])
def test_sample_inputs_load_and_validate(name):
    path = ROOT / "demo" / "sample_inputs" / name
    if not path.exists():
        pytest.skip("demo/sample_inputs not generated (scripts/make_sample_inputs.py)")
    inspection = service.inspect_file(path)
    mapping = service.suggested_mapping(inspection)
    report = service.validate_input(inspection, mapping)
    assert report.rows_kept == 1500 and report.n_classes == 4 and report.can_audit_labels
    assert "true_label" not in " ".join(inspection.dataframe.columns).lower()


def test_sample_input_builder_flips_a_fixed_share_and_hides_the_truth(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_sample_inputs

    art = build_demo.build_dev_artifact(n_train=300, n_test=60, inject=False)
    info = make_sample_inputs.build(tmp_path, n_rows=200, wrong_fraction=0.1, artifact=art)
    assert info["rows"] == 200 and info["wrong_labels"] == 20
    df = pd.read_csv(info["csv"])
    assert list(df.columns) == ["text", "label"] and len(df) == 200
    lines = Path(info["fasttext"]).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 200 and all(line.startswith("__label__") for line in lines)


# ---------------------------------------------------------------------------
# offline guarantee
# ---------------------------------------------------------------------------


def test_every_page_endpoint_works_with_the_network_blocked(mock_build, tmp_path, monkeypatch):
    """No sockets to anything but this machine, no API keys: every dataset GET endpoint answers, and the built app is self-contained."""
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    attempts: List[Any] = []
    original = socket.socket.connect

    def watch(self, address, *a, **k):
        host = address[0] if isinstance(address, tuple) else str(address)
        if host not in ("127.0.0.1", "::1", "localhost"):
            attempts.append(address)
            raise OSError("network blocked by the test")
        return original(self, address, *a, **k)

    monkeypatch.setattr(socket.socket, "connect", watch)
    app = create_app(runs_dir=tmp_path / "runs", demo_dir=mock_build / "demo", reports_dir=tmp_path / "no_reports",
                     cache_dir=tmp_path / "cache", llm_cache_path=tmp_path / "llm.db")
    ds = build_demo.AG_NAME
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.post(f"/api/demo/{ds}/reset").status_code == 200
        paths = app.openapi()["paths"]
        checked = 0
        for template, ops in paths.items():
            if "get" not in ops:
                continue
            params = ops["get"].get("parameters", [])
            path_params = {p["name"] for p in params if p["in"] == "path"}
            required_query = [p for p in params if p["in"] == "query" and p.get("required")]
            if path_params - {"ds"} or required_query or template.startswith("/api/benchmark/figures"):
                continue
            url = template.replace("{ds}", ds)
            if "{" in url or url.endswith("/events"):  # event streams stay open
                continue
            response = client.get(url)
            if url.endswith("/llm/plan") and response.status_code == 409:  # prebuilt demo: no live judge, by design
                assert response.json()["code"] == "live_llm_unavailable_for_prebuilt_run"
                continue
            assert response.status_code == 200, f"{url}: {response.status_code} {response.text[:200]}"
            checked += 1
        assert checked >= 15, checked
        # the built web app and every route it serves are plain local files
        for route in ("/", f"/d/{ds}/overview", f"/d/{ds}/map", "/help"):
            page = client.get(route)
            assert page.status_code == 200 and "<div id=\"root\">" in page.text
    index = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"""(?:src|href)=["']https?://""", index), "the built page must not load anything from the internet"
    for css in (STATIC_DIR / "assets").glob("*.css"):
        assert not re.search(r"url\(\s*[\"']?https?://", css.read_text(encoding="utf-8"))
    assert attempts == []


# ---------------------------------------------------------------------------
# no hard-coded results in display code
# ---------------------------------------------------------------------------

# Percent literals that are labels or axis ends, not results.
ALLOWED_PERCENT_LITERALS = {
    ("frontend/src/pages/Budget.tsx", "1%"), ("frontend/src/pages/Budget.tsx", "20%"),
    ("frontend/src/pages/Overview.tsx", "5%"), ("frontend/src/pages/Research.tsx", "5%"), ("frontend/src/pages/Research.tsx", "95%"),
}
PERCENT = re.compile(r"(?<![\w.#])(\d+(?:\.\d+)?)\s?%")
FORMAT_WITH_LITERAL = re.compile(r"\bfmt(?:Int|Pct|Score|Usd|Bytes|Seconds)\(\s*-?\d")
KPI_NUMBER_VALUE = re.compile(r"<KpiCard[^>]*\bvalue=(?:\{\s*-?\d|\"\s*-?\d)")


def _display_sources() -> List[Path]:
    src = ROOT / "frontend" / "src"
    files = [p for sub in ("pages", "components", "layouts", "charts") for p in (src / sub).rglob("*.ts*")]
    return [p for p in files if ".test." not in p.name]


LAYOUT_SIZE = re.compile(r"\b(?:width|height|barWidth|barCategoryGap|left|right|top|bottom|radius|center|size)\s*:\s*'\d+%'")


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = LAYOUT_SIZE.sub("", text)  # CSS / chart layout sizes such as width: '100%' are not results
    return re.sub(r"(?m)^\s*//.*$|(?<=\s)//\s.*$", "", text)


def test_front_end_display_code_has_no_hard_coded_results():
    files = _display_sources()
    assert len(files) > 30
    problems: List[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        text = _strip_comments(path.read_text(encoding="utf-8"))
        for match in PERCENT.finditer(text):
            literal = f"{match.group(1)}%"
            if (rel, literal) not in ALLOWED_PERCENT_LITERALS:
                problems.append(f"{rel}: percent literal {literal}")
        for rx, what in ((FORMAT_WITH_LITERAL, "number literal passed to a formatter"), (KPI_NUMBER_VALUE, "KpiCard value is a literal number")):
            for match in rx.finditer(text):
                problems.append(f"{rel}: {what}: {match.group(0)[:40]}")
    assert problems == []


def test_server_display_strings_have_no_hard_coded_results():
    """Strings that reach the user (service.py and the API routers) must not contain a literal percentage."""
    files = [ROOT / "datadoctor" / "service.py", *sorted((ROOT / "datadoctor" / "api" / "routers").glob("*.py"))]
    problems: List[str] = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Module, ast.AsyncFunctionDef))
                      and n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                for match in PERCENT.finditer(node.value):
                    problems.append(f"{path.relative_to(ROOT).as_posix()}:{node.lineno}: {match.group(0)!r} in {node.value[:50]!r}")
    assert problems == [], "\n".join(problems)


# ---------------------------------------------------------------------------
# P8: friendly errors with codes (tracebacks stay in the log)
# ---------------------------------------------------------------------------


def test_api_errors_have_a_friendly_message_and_a_code(mock_build, tmp_path):
    app = create_app(runs_dir=tmp_path / "runs", demo_dir=mock_build / "demo", reports_dir=tmp_path / "none",
                     cache_dir=tmp_path / "cache", llm_cache_path=tmp_path / "llm.db")
    ds = build_demo.AG_NAME

    @app.get("/api/_boom", include_in_schema=False)
    def boom():
        raise RuntimeError("secret internal detail /home/x/key.py line 12")

    app.router.routes.insert(0, app.router.routes.pop())  # ahead of the catch-all 404

    with TestClient(app, raise_server_exceptions=False) as client:
        cases = [
            (client.get("/api/nope/nothing/here"), 404, "not_found"),
            (client.get("/api/not-a-dataset/summary"), 404, "not_found"),
            (client.get(f"/api/{ds}/queue", params={"page": "abc"}), 422, "invalid_request"),
            (client.post(f"/api/{ds}/decisions", json={"sample_id": 0, "decision": "bogus"}), 422, "invalid_request"),
            (client.get("/api/_boom"), 500, "server_error"),
        ]
        for response, status, code in cases:
            body = response.json()
            assert response.status_code == status, (response.request.url, response.status_code, body)
            assert body["code"] == code and isinstance(body["detail"], str) and body["detail"].strip()
            assert "Traceback" not in response.text and "secret internal detail" not in response.text and ".py" not in response.text


def test_windows_unsafe_upload_names_are_made_safe(mock_build, tmp_path):
    """P8 Windows path safety: run ids are hex hashes; an uploaded file name never reaches the disk with characters Windows rejects."""
    from conftest import FIXTURE_INPUTS

    app = create_app(runs_dir=tmp_path / "runs", demo_dir=mock_build / "demo", reports_dir=tmp_path / "none",
                     cache_dir=tmp_path / "cache", llm_cache_path=tmp_path / "llm.db")
    with TestClient(app) as client:
        r = client.post("/api/datasets/upload", files={"file": ('we:ird*na?me<>|".csv', (FIXTURE_INPUTS / "clean.csv").read_bytes(), "text/csv")})
        assert r.status_code == 200, r.text
        name = r.json()["file_name"]
        assert not re.search(r'[<>:"/\\|?*]', name) and name.endswith(".csv")
    for path in (tmp_path / "runs").rglob("*"):
        assert not re.search(r'[<>:"|?*]', path.name), path
    assert re.fullmatch(r"[0-9a-f]{12}h?", service.compute_run_id("x", service.ColumnMapping(text_col="t", label_col="l"), service.AuditSettings()))
