"""P2: universal input (any CSV or text file)."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import FIXTURE_INPUTS
from datadoctor import service
from datadoctor.io import universal
from datadoctor.io.universal import InputError, inspect_file, prepare_labelled_frame, sniff_delimiter

# file -> (format, text_col, label_col, split_col, id_col)
EXPECTED = {
    "clean.csv": ("csv", "text", "label", None, "id"),
    "semicolon.csv": ("csv", "headline", "topic", None, None),
    "cp1252_accents.csv": ("csv", "Comment", "Class", None, None),
    "tabbed.tsv": ("tsv", "sentence", "tag", None, None),
    "records.jsonl": ("jsonl", "body", "label", None, "uid"),
    "records.json": ("json", "text", "category", None, None),
    "spreadsheet.xlsx": ("excel", "Text", "Label", None, None),
    "fasttext.txt": ("fasttext", "text", "label", None, None),
    "label_text.txt": ("tab_text", "text", "label", None, None),
    "text_label.txt": ("tab_text", "text", "label", None, None),
    "folder_per_class.zip": ("folder_zip", "text", "label", None, "file"),
    "unlabelled.csv": ("csv", "text", None, None, "id"),
    "messy.csv": ("csv", "text", "label", None, None),
    "numeric_labels.csv": ("csv", "content", "target", None, None),
    "splits_val_dev.csv": ("csv", "text", "label", "split", None),
}
LABELLED = [name for name, exp in EXPECTED.items() if exp[2] is not None]


def test_every_fixture_is_covered():
    assert {p.name for p in FIXTURE_INPUTS.iterdir()} == set(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_fixture_format_and_suggested_columns(name):
    fmt, text_col, label_col, split_col, id_col = EXPECTED[name]
    ins = inspect_file(FIXTURE_INPUTS / name)
    s = ins.suggestion
    assert ins.format == fmt
    assert (s.text_col, s.label_col, s.split_col, s.id_col) == (text_col, label_col, split_col, id_col)
    assert len(ins.sha256) == 64
    texts = ins.dataframe[text_col].dropna().astype(str)
    assert texts.str.len().mean() > 30  # real sentences, not labels or ids


@pytest.mark.parametrize("name", sorted(LABELLED))
def test_labelled_fixtures_validate_for_audit(name):
    ins = inspect_file(FIXTURE_INPUTS / name)
    s = ins.suggestion
    frame, report = prepare_labelled_frame(
        ins.dataframe, s.text_col, s.label_col, split_col=s.split_col, id_col=s.id_col, encoding=ins.encoding, count_tokens=False
    )
    assert report.can_audit_labels, report.blocking_reason
    assert report.n_classes == 3
    assert report.rows_kept == len(frame) <= report.rows_read
    assert set(frame[universal.SPLIT_COL]) <= {"train", "test"}
    assert sum(report.class_counts.values()) == report.split_counts["train"]


def test_text_fields_are_parsed_exactly():
    expected_first = "The striker won the final in straight sets on Saturday."
    for name in ("clean.csv", "semicolon.csv", "tabbed.tsv", "records.json", "spreadsheet.xlsx", "fasttext.txt",
                 "label_text.txt", "text_label.txt"):
        ins = inspect_file(FIXTURE_INPUTS / name)
        first = ins.dataframe[ins.suggestion.text_col].iloc[0]
        label = ins.dataframe[ins.suggestion.label_col].iloc[0]
        assert (first, label) == (expected_first, "sport"), name


def test_tab_text_order_is_detected():
    assert inspect_file(FIXTURE_INPUTS / "label_text.txt").details["order"] == "label_text"
    assert inspect_file(FIXTURE_INPUTS / "text_label.txt").details["order"] == "text_label"


def test_cp1252_file_is_decoded_with_a_warning():
    ins = inspect_file(FIXTURE_INPUTS / "cp1252_accents.csv")
    assert ins.encoding == "cp1252"
    assert any("not UTF-8" in w for w in ins.warnings)
    joined = " ".join(ins.dataframe["Comment"])
    for word in ("Café", "Zürich", "Señor", "Müller", "Bogotá", "€50", "“expert”"):
        assert word in joined


def test_utf8_bom_is_recognised(tmp_path):
    p = tmp_path / "bom.csv"
    p.write_bytes(b"\xef\xbb\xbf" + (FIXTURE_INPUTS / "clean.csv").read_bytes())
    ins = inspect_file(p)
    assert ins.encoding == "utf-8-sig" and list(ins.dataframe.columns)[0] == "id"


def test_semicolon_delimiter_is_sniffed_despite_commas_in_text():
    ins = inspect_file(FIXTURE_INPUTS / "semicolon.csv")
    assert ins.details["delimiter"] == ";"
    assert list(ins.dataframe.columns) == ["headline", "topic"]
    assert sniff_delimiter('text,label\n"a; b; c",x\n"d; e",y\n') == ","


def test_folder_on_disk_matches_zip(tmp_path):
    with zipfile.ZipFile(FIXTURE_INPUTS / "folder_per_class.zip") as zf:
        zf.extractall(tmp_path)
    folder = inspect_file(tmp_path / "news")
    zipped = inspect_file(FIXTURE_INPUTS / "folder_per_class.zip")
    assert folder.format == "folder"
    cols = ["file", "text", "label"]
    pd.testing.assert_frame_equal(folder.dataframe[cols], zipped.dataframe[cols])
    # A parent folder holding the dataset folder is handled too (common root stripped).
    root = inspect_file(tmp_path)
    assert set(root.dataframe["label"]) == {"sport", "finance", "tech"}


def test_folder_with_split_level(tmp_path):
    for split, n in (("train", 30), ("validation", 9)):
        for i in range(n):
            label = ["sport", "finance", "tech"][i % 3]
            d = tmp_path / "data" / split / label
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{i}.txt").write_text(f"{label} document number {i} for the {split} split", encoding="utf-8")
    ins = inspect_file(tmp_path / "data")
    assert ins.suggestion.split_col == "split" and ins.suggestion.label_col == "label"
    _, report = prepare_labelled_frame(ins.dataframe, "text", "label", split_col="split", count_tokens=False)
    assert report.split_counts == {"train": 30, "test": 9}
    assert any("val/dev" in w for w in report.warnings)


def test_messy_file_reports_its_problems_without_crashing():
    ins = inspect_file(FIXTURE_INPUTS / "messy.csv")
    frame, report = prepare_labelled_frame(ins.dataframe, "text", "label", id_col="id", encoding=ins.encoding)
    assert report.rows_read == 50
    assert report.dropped_empty_text == 3  # "", whitespace-only, and the fully empty row
    assert [e["row"] for e in report.dropped_empty_text_examples] == [4, 12, 24]
    assert report.dropped_missing_label == 3
    assert [e["row"] for e in report.dropped_missing_label_examples] == [8, 20, 32]
    assert all(e["text"] for e in report.dropped_missing_label_examples)
    assert report.rows_kept == 44 == len(frame)
    assert report.duplicate_ids == 1 and report.duplicate_id_examples == ["m001"]
    assert report.long_texts == 1 and report.token_count_method in {"tokenizer:minilm_l6", "estimate"}
    assert set(report.class_counts) == {"sport", "finance", "tech"}  # "sport " was stripped
    assert report.encoding == "utf-8"
    assert report.can_audit_labels
    json.dumps(report.to_dict())  # serialisable for run.json


def test_numeric_labels_stay_integers():
    ins = inspect_file(FIXTURE_INPUTS / "numeric_labels.csv")
    frame, report = prepare_labelled_frame(ins.dataframe, "content", "target", count_tokens=False)
    assert report.dropped_missing_label == 2
    assert set(report.class_counts) == {"0", "1", "2"}
    assert all(isinstance(v, int) for v in frame["target"])


def test_val_and_dev_map_to_test_with_a_warning():
    ins = inspect_file(FIXTURE_INPUTS / "splits_val_dev.csv")
    _, report = prepare_labelled_frame(ins.dataframe, "text", "label", split_col="split", count_tokens=False)
    assert report.split_counts == {"train": 42, "test": 18}
    assert any("12 row(s) marked val/dev" in w for w in report.warnings)


def test_unknown_split_values_block_the_audit():
    df = pd.DataFrame({"text": [f"text {i}" for i in range(40)], "label": ["a", "b"] * 20, "part": ["train", "holdout"] * 20})
    _, report = prepare_labelled_frame(df, "text", "label", split_col="part", count_tokens=False)
    assert not report.can_audit_labels and "holdout" in report.blocking_reason


@pytest.mark.parametrize(
    "rows,labels,fragment",
    [(10, ["a", "b"], "10 labelled training row(s)"), (30, ["a"], "only 1 class")],
)
def test_hard_limits_block_label_audit_but_keep_hygiene(rows, labels, fragment):
    df = pd.DataFrame({"text": [f"sentence number {i}" for i in range(rows)], "label": (labels * rows)[:rows]})
    _, report = prepare_labelled_frame(df, "text", "label", count_tokens=False)
    assert not report.can_audit_labels
    assert "Not enough data to audit labels" in report.blocking_reason and fragment in report.blocking_reason
    assert report.hygiene_only_available


def test_rare_classes_are_reported():
    df = pd.DataFrame({"text": [f"sentence number {i}" for i in range(31)], "label": ["a", "b"] * 15 + ["c"]})
    _, report = prepare_labelled_frame(df, "text", "label", count_tokens=False)
    assert report.rare_classes == {"c": 1} and report.can_audit_labels


@pytest.mark.parametrize(
    "name,content,fragment",
    [
        ("empty.csv", b"", "empty"),
        ("blank.txt", b"\n\n  \n", "empty"),
        ("garbage.csv", bytes(range(256)) * 4, "binary"),
        ("old.xls", b"\xd0\xcf\x11\xe0 not really", ".xlsx"),
        ("broken.xlsx", b"PK\x03\x04 broken", "Excel"),
        ("broken.zip", b"PK\x03\x04 broken", "zip"),
        ("scalar.json", b"42", "list of records"),
        ("bad.json", b"[{\"text\": \"a\",}]", "not valid"),
        ("nothing.jsonl", b"1\n2\n", "No JSON records"),
    ],
)
def test_bad_files_give_clear_messages(tmp_path, name, content, fragment):
    p = tmp_path / name
    p.write_bytes(content)
    with pytest.raises(InputError, match=None) as err:
        inspect_file(p)
    assert fragment.lower() in str(err.value).lower()


def test_missing_file_and_missing_column_are_clear(tmp_path):
    with pytest.raises(InputError, match="not found"):
        inspect_file(tmp_path / "nope.csv")
    ins = inspect_file(FIXTURE_INPUTS / "clean.csv")
    with pytest.raises(InputError, match="'category' is not in the file"):
        prepare_labelled_frame(ins.dataframe, "text", "category")


def test_zip_with_one_data_file(tmp_path):
    p = tmp_path / "wrapped.zip"
    with zipfile.ZipFile(p, "w") as zf:
        zf.write(FIXTURE_INPUTS / "tabbed.tsv", "export/tabbed.tsv")
    ins = inspect_file(p)
    assert ins.format == "zip:tsv" and ins.suggestion.label_col == "tag"


def test_malformed_csv_lines_are_skipped_with_a_warning(tmp_path):
    p = tmp_path / "ragged.csv"
    lines = ["text,label"] + [f"row number {i},{'ab'[i % 2]}" for i in range(30)]
    lines.insert(5, "a,b,c,d,e")
    p.write_text("\n".join(lines), encoding="utf-8")
    ins = inspect_file(p)
    assert len(ins.dataframe) == 30
    assert any("malformed" in w for w in ins.warnings)


def test_load_from_csv_delegates_to_the_universal_reader():
    from datadoctor.io.loaders import load_from_csv

    art = load_from_csv(FIXTURE_INPUTS / "clean.csv", text_col="text", label_col="label", split_col=None)
    ref = pd.read_csv(FIXTURE_INPUTS / "clean.csv")
    assert art.raw_references == ref["text"].tolist()
    assert art.class_names == sorted(ref["label"].unique())
    semi = load_from_csv(FIXTURE_INPUTS / "semicolon.csv", text_col="headline", label_col="topic")
    assert len(semi.raw_references) == 45


# ---------------------------------------------------------------------------
# Service integration
# ---------------------------------------------------------------------------


@pytest.fixture
def dirs(tmp_path):
    return {"runs_dir": tmp_path / "runs", "cache_dir": tmp_path / "cache", "llm_cache_path": tmp_path / "llm.db"}


@pytest.mark.parametrize("name", ["semicolon.csv", "fasttext.txt", "folder_per_class.zip", "messy.csv", "splits_val_dev.csv"])
def test_service_audits_fixtures_with_suggested_mapping(name, fake_extractor, dirs):
    result = service.run_audit(FIXTURE_INPUTS / name, None, service.AuditSettings(llm_provider="none"), **dirs)
    run = result.run
    exp = EXPECTED[name]
    assert run["input"]["format"] == exp[0]
    assert run["column_mapping"]["text_col"] == exp[1] and run["column_mapping"]["label_col"] == exp[2]
    validation = run["validation"]
    assert validation["can_audit_labels"] and validation["rows_kept"] == run["n_rows"]
    scores = service.load_run(result.run_dir).scores
    assert len(scores) == validation["rows_kept"]
    # source_row points back at the parsed row, so every kept text matches the file.
    original = service.inspect_file(FIXTURE_INPUTS / name).dataframe[exp[1]].astype(str)
    assert (original.iloc[scores["source_row"]].to_numpy() == scores["text"].to_numpy()).all()


def test_messy_run_records_the_validation_report(fake_extractor, dirs):
    mapping = service.ColumnMapping(text_col="text", label_col="label", id_col="id")
    result = service.run_audit(FIXTURE_INPUTS / "messy.csv", mapping, service.AuditSettings(llm_provider="none"), **dirs)
    v = result.run["validation"]
    assert (v["dropped_empty_text"], v["dropped_missing_label"], v["duplicate_ids"]) == (3, 3, 1)
    assert any("more than once" in w for w in result.run["warnings"])


def test_service_refuses_too_small_file_but_scans_hygiene(tmp_path, fake_extractor, dirs):
    p = tmp_path / "tiny.csv"
    pd.DataFrame({"text": [f"short text {i}" for i in range(12)] + ["short text 0"], "label": ["a", "b"] * 6 + ["a"]}).to_csv(p, index=False)
    with pytest.raises(service.AuditError, match="Not enough data"):
        service.run_audit(p, None, service.AuditSettings(), **dirs)
    hygiene = service.run_hygiene_only(p, runs_dir=dirs["runs_dir"], cache_dir=dirs["cache_dir"])
    assert hygiene.run["kind"] == "hygiene_only"
    assert hygiene.run["hygiene_summary"]["n_exact_duplicate_pairs"] == 1


def test_hygiene_only_on_unlabelled_fixture_points_at_source_rows(fake_extractor, dirs):
    result = service.run_hygiene_only(FIXTURE_INPUTS / "unlabelled.csv", runs_dir=dirs["runs_dir"], cache_dir=dirs["cache_dir"])
    hyg = service.load_run(result.run_dir).hygiene
    exact = hyg[hyg["issue"] == "exact_dup"]
    rows = set(exact["source_row_i"]) | set(exact["source_row_j"])
    assert rows == {0, 5, 17, 29}
    assert (exact["text_i"] == exact["text_j"]).all()
    assert "label_i" not in hyg.columns and "label_conflict" not in set(hyg["issue"])
    assert result.run["validation"]["has_labels"] is False


def test_cli_inspect_shows_the_validation_report():
    from typer.testing import CliRunner

    from datadoctor.cli import app

    out = CliRunner().invoke(app, ["inspect", str(FIXTURE_INPUTS / "messy.csv"), "--id-col", "id"])
    assert out.exit_code == 0, out.output
    for fragment in ("Rows kept: 44", "dropped 3 empty text, 3 missing label", "more than once", "Ready for a label audit"):
        assert fragment in out.output.replace("\n", " ")
    bad = CliRunner().invoke(app, ["inspect", str(FIXTURE_INPUTS / "nope.csv")])
    assert bad.exit_code == 1 and "Traceback" not in bad.output


def test_numeric_label_class_names_through_the_service():
    ins = service.inspect_file(FIXTURE_INPUTS / "numeric_labels.csv")
    art = service.load_dataset(ins, service.suggested_mapping(ins), service.AuditSettings())
    assert art.class_names == ["0", "1", "2"] and len(art.sample_ids) == 43
