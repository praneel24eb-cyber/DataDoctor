"""Data-quality scan (no label needed): the user's real district file plus synthetic cases."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datadoctor import quality

FIXTURE = Path(__file__).parent / "fixtures" / "intake" / "district_land_metrics.csv"


@pytest.fixture(scope="module")
def district(tmp_path_factory):
    out = tmp_path_factory.mktemp("quality")
    before = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    result = quality.scan_file(FIXTURE, out)
    assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == before  # the original is untouched
    return result, out


def test_district_profile_flags_constant_and_id_columns(district):
    result, _ = district
    by = {p["column"]: p for p in result.profile}
    assert result.n_rows == 500 and by["year"]["flags"] == ["constant"] and by["district_id"]["flags"] == ["id"]
    assert result.summary["analysed_columns"] == ["cropland_area_ha", "degraded_fraction", "change_rate"]
    assert result.summary["constant_columns"] == ["year"] and result.summary["id_columns"] == ["district_id"]


def test_district_has_no_duplicates_one_cropland_outlier_and_12_sign_anomalies(district):
    result, _ = district
    assert result.summary["duplicates"] == 0 and result.summary["near_duplicates"] == 0
    outliers = [f for f in result.findings if f["check"] == "outlier"]
    assert [(f["id"], f["column"]) for f in outliers] == [("District_210", "cropland_area_ha")]
    assert "43.78 is 3.9 robust SDs above the median 24.59" in outliers[0]["reason"]
    signs = [f for f in result.findings if f["check"] == "sign_anomaly"]
    assert len(signs) == 12 and all(f["column"] == "change_rate" and f["value"] > 0 for f in signs)
    assert "is positive, but 97.6% of the non-zero values are negative" in signs[0]["reason"]


def test_annotated_csv_and_report_are_written_and_say_it_is_not_label_detection(district):
    result, out = district
    annotated = pd.read_csv(out / "annotated.csv")
    assert len(annotated) == 500 and {"dq_outlier", "dq_sign_anomaly", "dq_any_flag", "dq_reasons"} <= set(annotated.columns)
    assert annotated.loc[annotated["district_id"] == "District_210", "dq_outlier"].item()
    assert annotated["dq_sign_anomaly"].sum() == 12
    original = pd.read_csv(FIXTURE)
    assert annotated[list(original.columns)].equals(original)  # original columns are unchanged, flags are added
    page = (out / "report.html").read_text(encoding="utf-8")
    assert "not label-error detection" in page and "District_210" in page and "http" not in page.replace("</html", "")


def test_exact_duplicates_ignore_id_columns_and_are_reported():
    df = pd.DataFrame({"row_id": range(40), "a": list(np.arange(39)) + [3], "b": list(np.arange(39) * 2.5) + [7.5]})
    result = quality.scan_frame(df)
    assert result.summary["duplicates"] == 1
    assert result.findings[0]["check"] == "duplicate" and result.findings[0]["row"] == 40


def test_clean_random_data_has_few_flags():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"u": rng.normal(size=300), "v": rng.normal(size=300), "w": rng.normal(size=300)})
    result = quality.scan_frame(df)
    assert result.summary["duplicates"] == 0 and result.summary["sign_anomaly_rows"] == 0
    assert result.summary["rows_flagged"] <= 2


def test_a_planted_unusual_combination_is_found_as_multivariate_outlier():
    rng = np.random.default_rng(1)
    x = rng.normal(size=300)
    df = pd.DataFrame({"u": x, "v": x + rng.normal(scale=0.1, size=300), "w": rng.normal(size=300)})
    df.loc[0, ["u", "v"]] = [2.0, -2.0]
    result = quality.scan_frame(df)
    assert result.annotated.loc[0, "dq_multivariate_outlier"] and "Unusual combination" in result.annotated.loc[0, "dq_reasons"]


def test_range_anomaly_on_a_fraction_column():
    df = pd.DataFrame({"x": np.linspace(1, 100, 100), "loss_fraction": list(np.linspace(0, 1, 99)) + [1.7]})
    result = quality.scan_frame(df)
    assert [f["row"] for f in result.findings if f["check"] == "range_anomaly"] == [100]


def test_tiny_file_is_explained_not_an_error(tmp_path):
    p = tmp_path / "tiny.csv"
    p.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    with pytest.raises(Exception, match="at least 5"):
        quality.scan_file(p, tmp_path / "out")
