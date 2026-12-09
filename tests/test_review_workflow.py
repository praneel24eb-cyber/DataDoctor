import json

import pandas as pd

from datadoctor.review import ReviewStore, dataset_fingerprint, export_decisions


def test_append_only_latest_wins_without_overwriting_original_labels(tmp_path):
    scores = tmp_path / "scores.csv"
    pd.DataFrame({"sample_id": [10, 11], "given_label": [1, 2], "fused_score": [.9, .1]}).to_csv(scores, index=False)
    fingerprint = dataset_fingerprint(["a" * 40, "b" * 40], ["one", "two"])
    store = ReviewStore(tmp_path / "review.sqlite")
    first = store.add(fingerprint=fingerprint, sample_id=10, sample_sha1="a" * 40, original_label=1,
        decision="accept_suggestion", suggested_label=0, suggestion_source="llm")
    second = store.add(fingerprint=fingerprint, sample_id=10, sample_sha1="a" * 40, original_label=1,
        decision="confirm_original")
    assert second > first and len(store.decisions(fingerprint)) == 2
    output, audit = export_decisions(scores, store, tmp_path / "corrected.csv", fingerprint=fingerprint)
    result = pd.read_csv(output)
    assert result.loc[0, "original_label"] == 1 and result.loc[0, "final_label"] == 1
    assert not bool(result.loc[0, "changed"])
    assert json.loads(audit.read_text())["decisions"][0]["decision_id"] == first
