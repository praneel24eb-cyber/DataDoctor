"""P4: corrections and outputs (export_run, build_report, CLI)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import FIXTURE_INPUTS
from datadoctor import service
from datadoctor.cli import app
from datadoctor.review.outputs import corrected_frame, hygiene_drops
from datadoctor.review.report import MOCK_BADGE
from datadoctor.service import AuditSettings, ColumnMapping

LABELLED_FIXTURES = sorted(
    p.name for p in FIXTURE_INPUTS.iterdir() if service.inspect_file(p).suggestion.label_col is not None
)
WORDS = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet")


@pytest.fixture
def dirs(tmp_path):
    return {"runs_dir": tmp_path / "runs", "cache_dir": tmp_path / "cache", "llm_cache_path": tmp_path / "llm.db"}


def _sha(path: Path) -> str:
    if path.is_dir():
        h = hashlib.sha256()
        for f in sorted(path.rglob("*")):
            if f.is_file():
                h.update(f.read_bytes())
        return h.hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _texts(n: int, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    return [" ".join(rng.choice(WORDS, size=8)) + f" item {i}" for i in range(n)]


def _audit(path, dirs, **settings):
    settings.setdefault("llm_provider", "mock")
    return service.run_audit(path, None, AuditSettings(**settings), **dirs)


def _scores_stub() -> pd.DataFrame:
    """Six rows covering every bucket and suggestion source."""
    return pd.DataFrame(
        {
            "sample_id": np.arange(6, dtype=np.int64),
            "text": [f"text {i}" for i in range(6)],
            "split": ["train"] * 5 + ["test"],
            "given_label": [0, 0, 1, 1, 2, 2],
            "route_bucket": ["auto_flag", "llm_judge", "human_queue", "auto_clear", "auto_flag", "test_split"],
            "fused_score": [0.9, 0.8, 0.5, 0.1, 0.85, np.nan],
            "llm_suggested_label": pd.array([pd.NA, 2, pd.NA, pd.NA, pd.NA, pd.NA], dtype="Int64"),
            "llm_source": ["none", "mock", "none", "none", "none", "none"],
            "suggested_label": pd.array([1, 2, 0, 1, 2, pd.NA], dtype="Int64"),
            "suggested_label_name": ["b", "c", "a", "b", "c", ""],
            "suggestion_source": ["probe", "llm", "probe", "probe", "probe", ""],
            "suggestion_confidence": [0.9, 0.7, 0.6, 0.9, 0.8, np.nan],
        }
    )


def _decision(did, sid, decision, final=None):
    return {"decision_id": did, "sample_id": sid, "decision": decision, "final_label": final}


# --- policies --------------------------------------------------------------------------


def test_reviewed_only_changes_nothing_without_decisions():
    out = corrected_frame(_scores_stub(), ["a", "b", "c"], [], "reviewed_only")
    assert not out["changed"].any() and set(out["label_source"]) == {"original"}
    assert list(out["final_label"]) == ["a", "a", "b", "b", "c", "c"]


def test_reviewed_plus_auto_flag_applies_only_auto_flag_rows():
    out = corrected_frame(_scores_stub(), ["a", "b", "c"], [], "reviewed_plus_auto_flag")
    changed = out.loc[out["changed"]]
    assert list(changed["sample_id"]) == [0]  # row 4's suggestion equals its label
    assert changed.iloc[0]["final_label"] == "b" and changed.iloc[0]["label_source"] == "auto_flag_suggested"


def test_reviewed_plus_llm_accepted_applies_only_llm_rows():
    out = corrected_frame(_scores_stub(), ["a", "b", "c"], [], "reviewed_plus_llm_accepted")
    changed = out.loc[out["changed"]]
    assert list(changed["sample_id"]) == [1]
    assert changed.iloc[0]["final_label"] == "c" and changed.iloc[0]["label_source"] == "llm_accepted"


def test_human_decision_overrides_policy_and_latest_wins():
    decisions = [
        _decision(1, 0, "accept_suggestion", 1),
        _decision(2, 0, "confirm_original", 0),  # latest: overrides both the earlier decision and auto_flag
        _decision(3, 1, "dismiss"),  # dismiss keeps the original label, even under an LLM policy
        _decision(4, 2, "custom_label", 2),
        _decision(5, 4, "skip"),  # skip defers: the policy still applies (no change here)
    ]
    for policy in service.EXPORT_POLICIES:
        out = corrected_frame(_scores_stub(), ["a", "b", "c"], decisions, policy).set_index("sample_id")
        assert out.loc[0, "final_label"] == "a" and out.loc[0, "label_source"] == "human" and out.loc[0, "decision_id"] == 2
        assert out.loc[1, "final_label"] == "a" and out.loc[1, "label_source"] == "human" and not out.loc[1, "changed"]
        assert out.loc[2, "final_label"] == "c" and out.loc[2, "changed"] and out.loc[2, "decision_id"] == 4
        assert out.loc[4, "label_source"] == "original" and pd.isna(out.loc[4, "decision_id"])


def test_unknown_policy_is_a_clear_error(fake_extractor, dirs):
    result = _audit(FIXTURE_INPUTS / "clean.csv", dirs)
    with pytest.raises(service.AuditError, match="Unknown export policy"):
        service.export_run(result.run_dir, "everything")


# --- hygiene drop flags -----------------------------------------------------------------


def test_hygiene_drops_keep_first_copy_and_drop_test_side_of_leaks():
    hyg = pd.DataFrame(
        [
            {"issue": "exact_dup", "sample_id_i": 1, "sample_id_j": 5, "split_i": "train", "split_j": "train", "similarity": 1.0, "detection": "sha1"},
            {"issue": "exact_dup", "sample_id_i": 1, "sample_id_j": 7, "split_i": "train", "split_j": "train", "similarity": 1.0, "detection": "sha1"},
            {"issue": "exact_dup", "sample_id_i": 5, "sample_id_j": 7, "split_i": "train", "split_j": "train", "similarity": 1.0, "detection": "sha1"},
            {"issue": "exact_dup", "sample_id_i": 2, "sample_id_j": 9, "split_i": "train", "split_j": "test", "similarity": 1.0, "detection": "sha1"},
            {"issue": "cross_split_leak", "sample_id_i": 2, "sample_id_j": 9, "split_i": "train", "split_j": "test", "similarity": 1.0, "detection": "sha1"},
            {"issue": "cross_split_leak", "sample_id_i": 8, "sample_id_j": 3, "split_i": "test", "split_j": "train", "similarity": 0.97, "detection": "mutual_knn"},
        ]
    )
    assert hygiene_drops(hyg, drop_exact_duplicates=False, drop_test_leakage=False) == {}
    dups = hygiene_drops(hyg, drop_exact_duplicates=True, drop_test_leakage=False)
    assert set(dups) == {5, 7} and dups[5]["related_sample_id"] == 1
    leaks = hygiene_drops(hyg, drop_exact_duplicates=False, drop_test_leakage=True)
    assert set(leaks) == {9, 8} and leaks[8]["related_sample_id"] == 3 and "near-duplicate" in leaks[8]["reason"]


def test_export_drop_flags_on_a_real_run(fake_extractor, dirs, tmp_path):
    texts = _texts(60)
    labels = [("x", "y", "z")[i % 3] for i in range(60)]
    splits = ["train"] * 50 + ["test"] * 10
    texts[10] = texts[3]  # exact duplicate inside train
    texts[55] = texts[4]  # train/test leakage
    path = tmp_path / "dups.csv"
    pd.DataFrame({"text": texts, "label": labels, "split": splits}).to_csv(path, index=False)
    result = _audit(path, dirs)

    plain = service.export_run(result.run_dir)
    assert len(pd.read_csv(plain["corrected_csv"])) == 60
    assert pd.read_csv(plain["dropped_rows"]).empty

    files = service.export_run(result.run_dir, drop_exact_duplicates=True, drop_test_leakage=True)
    corrected = pd.read_csv(files["corrected_csv"])
    dropped = pd.read_csv(files["dropped_rows"])
    assert set(dropped["sample_id"]) == {10, 55}
    assert len(corrected) == 60 - 2 and not corrected["sample_id"].isin([10, 55]).any()
    log = json.loads(files["audit_log"].read_text(encoding="utf-8"))
    assert log["drop_flags"] == {"drop_exact_duplicates": True, "drop_test_leakage": True}
    assert {d["sample_id"] for d in log["dropped_rows"]} == {10, 55}


# --- export files --------------------------------------------------------------------------


def test_export_writes_every_file_and_preserves_rows(fake_extractor, dirs):
    src = FIXTURE_INPUTS / "clean.csv"
    before = _sha(src)
    result = _audit(src, dirs)
    data = service.load_run(result.run_dir)
    sid = int(data.scores.loc[data.scores["split"] == "train", "sample_id"].iloc[0])
    given = int(data.scores.set_index("sample_id").loc[sid, "given_label"])
    new = (given + 1) % len(result.run["class_names"])
    did = service.record_decision(result.run_dir, sid, "custom_label", final_label=new, reviewer="tester")

    files = service.export_run(result.run_dir)
    for key in ("corrected_csv", "changes_only", "dropped_rows", "audit_log", "report_html", "report_md"):
        assert files[key].exists(), key
    assert "corrected_input_format" not in files  # comma CSV in: corrected.csv is the mirror
    corrected = pd.read_csv(files["corrected_csv"])
    assert list(corrected.columns[:12]) == [
        "sample_id", "text", "split", "original_label", "final_label", "label_source", "changed",
        "route_bucket", "fused_score", "decision_id", "original_label_id", "final_label_id",
    ]
    assert len(corrected) == len(data.scores)
    names = result.run["class_names"]
    assert set(corrected["final_label"]) <= set(names) and set(corrected["original_label"]) <= set(names)
    assert (corrected["original_label"] == [names[i] for i in data.scores["given_label"]]).all()
    row = corrected.set_index("sample_id").loc[sid]
    assert row["final_label"] == names[new] and row["label_source"] == "human" and int(row["decision_id"]) == did
    changes = pd.read_csv(files["changes_only"])
    assert list(changes["sample_id"]) == [sid]
    log = json.loads(files["audit_log"].read_text(encoding="utf-8"))
    assert log["policy"] == "reviewed_only" and log["input"]["sha256"] == result.run["input"]["sha256"]
    assert log["decisions"][0]["decision_id"] == did and log["datadoctor_version"]
    assert log["run"]["settings"]["seed"] == 42 and log["outputs"]["corrected_csv"]["sha256"]
    assert _sha(src) == before  # the original file is never modified


def test_each_policy_through_the_service(fake_extractor, dirs):
    result = _audit(FIXTURE_INPUTS / "ag_news_style.csv", dirs)
    seen = {}
    for policy in service.EXPORT_POLICIES:
        corrected = pd.read_csv(service.export_run(result.run_dir, policy)["corrected_csv"])
        changed = corrected.loc[corrected["changed"]]
        allowed = {"reviewed_only": set(), "reviewed_plus_llm_accepted": {"llm_judge"}, "reviewed_plus_auto_flag": {"auto_flag"}}[policy]
        assert set(changed["route_bucket"]) <= allowed
        assert set(changed["label_source"]) <= {"reviewed_only": set(), "reviewed_plus_llm_accepted": {"llm_accepted"},
                                                "reviewed_plus_auto_flag": {"auto_flag_suggested"}}[policy]
        seen[policy] = len(changed)
        log = json.loads((result.run_dir / "exports" / "audit_log.json").read_text(encoding="utf-8"))
        assert log["policy"] == policy and log["summary"]["rows_changed"] == len(changed)
    assert seen["reviewed_only"] == 0


def test_hygiene_only_run_cannot_be_exported_but_has_a_report(fake_extractor, dirs):
    result = service.run_hygiene_only(FIXTURE_INPUTS / "unlabelled.csv", runs_dir=dirs["runs_dir"], cache_dir=dirs["cache_dir"])
    assert (result.run_dir / "exports" / "report.html").exists()
    assert "hygiene report" in (result.run_dir / "exports" / "report.md").read_text(encoding="utf-8")
    with pytest.raises(service.AuditError, match="hygiene-only"):
        service.export_run(result.run_dir)


def _reload_pairs(path: Path) -> list:
    """(text, final label) pairs read back from an exported file with the universal reader."""
    insp = service.inspect_file(path)
    df = insp.dataframe
    label_col = "final_label" if "final_label" in df else insp.suggestion.label_col
    text_col = "text" if "text" in df else insp.suggestion.text_col
    return sorted((" ".join(str(t).split()), str(lbl)) for t, lbl in zip(df[text_col], df[label_col]))


@pytest.mark.parametrize("name", LABELLED_FIXTURES)
def test_corrected_file_round_trips_for_every_input_format(name, fake_extractor, dirs):
    result = _audit(FIXTURE_INPUTS / name, dirs)
    data = service.load_run(result.run_dir)
    n_classes = len(result.run["class_names"])
    train = data.scores.loc[data.scores["split"] == "train"]
    for _, row in train.head(2).iterrows():
        service.record_decision(result.run_dir, int(row["sample_id"]), "custom_label", final_label=(int(row["given_label"]) + 1) % n_classes)

    files = service.export_run(result.run_dir)
    corrected = pd.read_csv(files["corrected_csv"], dtype={"final_label": str, "original_label": str}, keep_default_na=False)
    assert int(corrected["changed"].sum()) == 2
    expected = sorted((" ".join(str(t).split()), str(lbl)) for t, lbl in zip(corrected["text"], corrected["final_label"]))
    mirror = files.get("corrected_input_format", files["corrected_csv"])
    fmt = result.run["input"]["format"]
    suffix = {"excel": ".xlsx", "fasttext": ".txt", "tab_text": ".txt", "folder_zip": ".zip", "folder": ".zip"}.get(fmt)
    if suffix:
        assert mirror.suffix == suffix
    assert _reload_pairs(mirror) == expected
    assert _reload_pairs(files["corrected_csv"]) == expected


def test_semicolon_input_gets_a_semicolon_mirror_and_a_comma_copy(fake_extractor, dirs):
    files = service.export_run(_audit(FIXTURE_INPUTS / "semicolon.csv", dirs).run_dir)
    assert files["corrected_input_format"].name == "corrected_semicolon.csv"
    assert ";" in files["corrected_input_format"].read_text(encoding="utf-8").splitlines()[0]
    assert files["corrected_csv"].read_text(encoding="utf-8").startswith("sample_id,text,")


# --- report ----------------------------------------------------------------------------------

EXTERNAL = re.compile(r"""(?:src|href|action|poster|data)\s*=\s*["']?\s*(?:https?:)?//|url\(|@import|<script|<link|<iframe|<img""", re.I)


def test_audit_writes_report_and_reports_the_stage(fake_extractor, dirs):
    stages = []
    result = service.run_audit(FIXTURE_INPUTS / "clean.csv", None, AuditSettings(llm_provider="mock"),
                               progress_cb=lambda s, f, m: stages.append(s), **dirs)
    assert stages[-1] == "report" and "report" in result.run["timings_s"]
    html = (result.run_dir / "exports" / "report.html").read_text(encoding="utf-8")
    md = (result.run_dir / "exports" / "report.md").read_text(encoding="utf-8")
    for needle in ("Dataset summary", "Estimated label-noise rate", "estimate", "Top ", "Data hygiene", "Review progress",
                   "Output files", "Settings used", "<svg"):
        assert needle in html, needle
    assert "Estimated label-noise rate" in md and "## Data hygiene" in md


def test_report_is_self_contained_offline(fake_extractor, dirs, tmp_path):
    texts = _texts(40)
    texts[0] = "see https://example.com/page and <script>alert(1)</script> " + texts[0]
    path = tmp_path / "urls.csv"
    pd.DataFrame({"text": texts, "label": [("x", "y")[i % 2] for i in range(40)]}).to_csv(path, index=False)
    result = _audit(path, dirs)
    html = service.build_report(result.run_dir)["report_html"].read_text(encoding="utf-8")
    assert not EXTERNAL.search(html), EXTERNAL.search(html)
    assert "&lt;script&gt;" in html  # sample text is escaped, never markup


def test_mock_rationales_show_the_badge(fake_extractor, dirs):
    result = _audit(FIXTURE_INPUTS / "ag_news_style.csv", dirs)
    scores_path = result.run_dir / "scores.parquet"
    scores = pd.read_parquet(scores_path)
    top = scores.loc[scores["scored"]].sort_values("fused_score", ascending=False).index[0]
    scores.loc[top, ["llm_source", "suggestion_source", "llm_rationale"]] = ["mock", "llm", "Mock rationale."]
    scores.to_parquet(scores_path, index=False)
    paths = service.build_report(result.run_dir)
    assert MOCK_BADGE in paths["report_html"].read_text(encoding="utf-8")
    assert MOCK_BADGE in paths["report_md"].read_text(encoding="utf-8")


def test_real_use_report_never_shows_ground_truth(fake_extractor, dirs, tmp_path):
    n = 60
    labels = [("x", "y", "z")[i % 3] for i in range(n)]
    truth = list(labels)
    truth[0] = "y"
    path = tmp_path / "bench.csv"
    pd.DataFrame({"text": _texts(n), "label": labels, "clean_label": truth}).to_csv(path, index=False)
    mapping = ColumnMapping(text_col="text", label_col="label", true_label_col="clean_label")
    bench = service.run_audit(path, mapping, AuditSettings(mode="benchmark", llm_provider="mock"), **dirs)
    real = service.run_audit(path, mapping, AuditSettings(mode="real-use", llm_provider="mock"), **dirs)
    bench_html = (bench.run_dir / "exports" / "report.html").read_text(encoding="utf-8")
    real_html = (real.run_dir / "exports" / "report.html").read_text(encoding="utf-8")
    assert "True label" in bench_html and "Measured noise rate" in bench_html
    assert "True label" not in real_html and "Measured noise rate" not in real_html and "ground truth" not in real_html.replace("no ground truth", "")
    corrected = pd.read_csv(service.export_run(real.run_dir)["corrected_csv"])
    assert not {"true_label", "is_noisy", "clean_label"} & set(corrected.columns)


def test_report_is_regenerated_at_export(fake_extractor, dirs):
    result = _audit(FIXTURE_INPUTS / "clean.csv", dirs)
    assert "No corrected dataset has been exported yet" in (result.run_dir / "exports" / "report.md").read_text(encoding="utf-8")
    service.export_run(result.run_dir, "reviewed_plus_auto_flag")
    md = (result.run_dir / "exports" / "report.md").read_text(encoding="utf-8")
    assert "Latest export" in md and "reviewed_plus_auto_flag" in md and "corrected.csv" in md


# --- CLI ---------------------------------------------------------------------------------------


def test_cli_export_and_report(fake_extractor, dirs):
    result = _audit(FIXTURE_INPUTS / "clean.csv", dirs)
    runner = CliRunner()
    out = runner.invoke(app, ["export", str(result.run_dir), "--policy", "reviewed_plus_auto_flag", "--drop-exact-duplicates", "--drop-test-leakage"])
    assert out.exit_code == 0, out.output
    assert "Policy reviewed_plus_auto_flag" in out.output
    log = json.loads((result.run_dir / "exports" / "audit_log.json").read_text(encoding="utf-8"))
    assert log["drop_flags"] == {"drop_exact_duplicates": True, "drop_test_leakage": True}
    out = runner.invoke(app, ["report", str(result.run_dir)])
    assert out.exit_code == 0 and "report.html" in out.output
    bad = runner.invoke(app, ["export", str(result.run_dir), "--policy", "nope"])
    assert bad.exit_code == 1 and "Unknown export policy" in bad.output and "Traceback" not in bad.output
    missing = runner.invoke(app, ["report", str(dirs["runs_dir"] / "nope")])
    assert missing.exit_code == 1 and "not a complete DataDoctor run" in missing.output
