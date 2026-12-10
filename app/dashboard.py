"""DataDoctor Phase-4 reviewer dashboard.

Run with ``streamlit run app/dashboard.py`` after installing ``.[ui]``.  The
interface deliberately separates benchmark-only evaluation from a real audit:
the latter never displays latent labels, noise masks, or oracle repair actions.
"""

from __future__ import annotations


def main() -> None:
    try:
        import streamlit as st
    except ImportError as exc:  # pragma: no cover - import is environment-specific
        raise SystemExit("Install the dashboard extra with `pip install -e .[ui]`.") from exc

    st.set_page_config(page_title="DataDoctor", layout="wide")
    st.title("DataDoctor · Text Label Audit")
    mode = st.sidebar.radio("Operating mode", ("Real-Use Mode", "Benchmark Mode"))
    st.sidebar.caption("Phase 4 supports text datasets only (AG News / compatible CSV).")
    is_benchmark = mode == "Benchmark Mode"

    if is_benchmark:
        st.warning("Benchmark Mode is for controlled research. Latent true labels may be used only for offline metrics and oracle comparisons.")
    else:
        st.info("Real-Use Mode hides benchmark-only ground truth and disables oracle evaluation. Reviewer decisions remain human-owned.")

    uploaded = st.file_uploader("Scores parquet from `datadoctor audit`", type=["parquet"])
    if uploaded is None:
        st.caption("Run `datadoctor audit ag_news --run-judge` first, then upload its scores parquet.")
        return
    import pandas as pd
    frame = pd.read_parquet(uploaded)
    scores_frame = frame.copy()
    restricted = ["true_label", "is_noisy"]
    if not is_benchmark:
        frame = frame.drop(columns=restricted, errors="ignore")
    elif not set(restricted).intersection(frame.columns):
        st.warning("This export has no benchmark ground truth; oracle metrics are unavailable.")

    st.metric("Training samples", len(frame))
    if "given_label" in frame:
        st.subheader("Label distribution")
        st.bar_chart(frame["given_label"].value_counts().sort_index())
    if "fused_score" in frame:
        st.subheader("Suspicion score distribution")
        scores = pd.to_numeric(frame["fused_score"], errors="coerce").dropna()
        if not scores.empty:
            score_bins = pd.cut(scores, bins=10, duplicates="drop", include_lowest=True)
            histogram = (
                pd.Series(score_bins.astype(str), name="score_bin")
                .value_counts(sort=False)
                .rename_axis("score_bin")
                .reset_index(name="count")
            )
            st.bar_chart(histogram, x="score_bin", y="count")
    if "reference_pool_degraded" in frame and frame["reference_pool_degraded"].any():
        st.warning("LLM reference pool degraded: at least one class lacked a trusted verified medoid.")
    hygiene_frame = pd.DataFrame()
    hygiene_upload = st.sidebar.file_uploader("Optional hygiene report CSV", type=["csv"])
    if hygiene_upload is not None:
        hygiene = pd.read_csv(hygiene_upload)
        hygiene_frame = hygiene
        st.subheader("Hygiene findings")
        st.bar_chart(hygiene["issue"].value_counts() if "issue" in hygiene else pd.Series([len(hygiene)], index=["issues"]))
    if "route_bucket" in frame:
        st.bar_chart(frame["route_bucket"].value_counts())
        bucket_tabs = st.tabs(["auto_flag", "llm_judge", "human_queue", "auto_clear"])
        for tab, bucket_name in zip(bucket_tabs, ["auto_flag", "llm_judge", "human_queue", "auto_clear"]):
            with tab:
                queue = frame[frame.route_bucket == bucket_name].sort_values("fused_score", ascending=False) if "fused_score" in frame else frame[frame.route_bucket == bucket_name]
                st.caption(f"{bucket_name}: {len(queue)} samples")
                st.dataframe(queue[[c for c in ("sample_id", "given_label", "fused_score", "llm_suggested_label", "llm_confidence") if c in queue]], use_container_width=True)
        chosen = st.selectbox("Review bucket", sorted(frame["route_bucket"].dropna().unique()))
        frame = frame.loc[frame["route_bucket"] == chosen]
    st.subheader("Reviewer decision")
    from datadoctor.review import ReviewStore
    db_path = st.sidebar.text_input("Review database", "review.sqlite")
    fingerprint = st.sidebar.text_input("Dataset fingerprint", help="Use the same fingerprint when exporting these decisions.")
    if not frame.empty and fingerprint:
        sample_id = st.selectbox("Sample", frame["sample_id"].astype(int).tolist())
        row = frame.loc[frame.sample_id.astype(int) == int(sample_id)].iloc[0]
        original = int(row["given_label"])
        if row.get("reference") is not None:
            st.write(str(row.get("reference")))
        view_columns = [c for c in ("u_v1", "u_v2", "u_v3", "u_v2_B") if c in row.index]
        if view_columns:
            st.bar_chart(pd.Series({c.removeprefix("u_"): row[c] for c in view_columns}))
        if not hygiene_frame.empty and {"sample_id_i", "sample_id_j"}.issubset(hygiene_frame.columns):
            related = hygiene_frame[(hygiene_frame.sample_id_i == sample_id) | (hygiene_frame.sample_id_j == sample_id)]
            st.caption("Hygiene relationships")
            st.dataframe(related, use_container_width=True)
        suggested = row.get("llm_suggested_label", None)
        suggested = int(suggested) if pd.notna(suggested) and int(suggested) >= 0 else None
        st.write(f"Original label: {original}")
        if suggested is not None:
            st.write(f"Suggested label: {suggested} · confidence {row.get('llm_confidence', float('nan'))}")
            st.caption(str(row.get("llm_rationale", "")))
        with st.form("record_review_decision"):
            decision = st.selectbox("Decision", ["confirm_original", "accept_suggestion", "custom_label", "dismiss", "skip"])
            custom_label = st.number_input("Final class index for custom_label", min_value=0, value=original)
            reviewer = st.text_input("Reviewer")
            note = st.text_input("Note")
            submit = st.form_submit_button("Save decision")
            if submit:
                store = ReviewStore(db_path)
                try:
                    store.add(fingerprint=fingerprint, sample_id=int(sample_id),
                        sample_sha1=str(row.get("sample_sha1", sample_id)), original_label=original,
                        suggested_label=suggested, suggestion_source="llm" if suggested is not None else None,
                        decision=decision, final_label=int(custom_label) if decision == "custom_label" else None,
                        reviewer=reviewer or None, note=note or None)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    st.success("Decision appended to review history.")
        saved_decisions = len(ReviewStore(db_path).decisions(fingerprint, latest_only=True))
        st.caption(f"Saved decisions: {saved_decisions} / {len(scores_frame)}")
        st.progress(min(1.0, saved_decisions / max(1, len(scores_frame))))
    elif not fingerprint:
        st.caption("Enter a dataset fingerprint in the sidebar to record reviewer decisions.")
    safe_columns = [column for column in ["sample_id", "given_label", "fused_score", "u_v1", "u_v2", "u_v3", "u_v2_B", "route_bucket", "llm_suggested_label", "llm_confidence", "llm_rationale"] if column in frame]
    st.dataframe(frame[safe_columns] if safe_columns else frame, use_container_width=True)
    if is_benchmark and {"true_label", "is_noisy"}.issubset(frame.columns):
        st.caption("Benchmark-only fields are intentionally not shown in the reviewer table; use evaluation reports for aggregate metrics.")
    if fingerprint:
        st.subheader("Export reviewed labels")
        if st.button("Prepare corrected CSV and audit log"):
            import tempfile
            from pathlib import Path
            from datadoctor.review import export_decisions
            with tempfile.TemporaryDirectory(prefix="datadoctor-review-") as temp_dir:
                temp_dir = Path(temp_dir)
                source = temp_dir / "scores.parquet"
                scores_frame.to_parquet(source, index=False)
                corrected, audit = export_decisions(source, ReviewStore(db_path), temp_dir / "corrected.csv", fingerprint=fingerprint)
                st.session_state["corrected_csv"] = corrected.read_bytes()
                st.session_state["review_audit"] = audit.read_bytes()
        if st.session_state.get("corrected_csv"):
            st.download_button("Download corrected CSV", st.session_state["corrected_csv"], file_name="corrected.csv", mime="text/csv")
            st.download_button("Download audit log", st.session_state["review_audit"], file_name="audit_log.json", mime="application/json")


if __name__ == "__main__":
    main()
