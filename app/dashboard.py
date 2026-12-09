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
    restricted = ["true_label", "is_noisy"]
    if not is_benchmark:
        frame = frame.drop(columns=restricted, errors="ignore")
    elif not set(restricted).intersection(frame.columns):
        st.warning("This export has no benchmark ground truth; oracle metrics are unavailable.")

    st.metric("Training samples", len(frame))
    if "route_bucket" in frame:
        st.bar_chart(frame["route_bucket"].value_counts())
        chosen = st.selectbox("Review bucket", sorted(frame["route_bucket"].dropna().unique()))
        frame = frame.loc[frame["route_bucket"] == chosen]
    safe_columns = [column for column in ["sample_id", "given_label", "fused_score", "route_bucket", "llm_suggested_label", "llm_confidence", "llm_rationale"] if column in frame]
    st.dataframe(frame[safe_columns] if safe_columns else frame, use_container_width=True)
    if is_benchmark and {"true_label", "is_noisy"}.issubset(frame.columns):
        st.caption("Benchmark-only fields are intentionally not shown in the reviewer table; use evaluation reports for aggregate metrics.")


if __name__ == "__main__":
    main()
