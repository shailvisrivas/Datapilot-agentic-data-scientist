import pandas as pd
import streamlit as st

from cleaner import CleaningPlan
from datapilot import execute, propose

st.set_page_config(page_title="DataPilot", page_icon="🧭", layout="wide")
st.title("DataPilot: Agentic AI Data Scientist")
st.caption("Upload a CSV, review the plan, approve it, and get models with a built-in quality check.")

uploaded = st.file_uploader("Upload a CSV file", type="csv")
if uploaded is None:
    st.info("Upload a CSV to begin.")
    st.stop()

df = pd.read_csv(uploaded)

st.subheader("1. Your data")
st.write(f"{df.shape[0]} rows, {df.shape[1]} columns")
st.dataframe(df.head(10))

target = st.selectbox("Which column do you want to predict?", df.columns)
if df[target].nunique() > 10:
    st.error("DataPilot currently supports classification targets (up to 10 classes).")
    st.stop()

key = (uploaded.name, target)

if st.button("Analyze with DataPilot"):
    with st.spinner("The Profiler agent is inspecting your data..."):
        analysis, plan = propose(df, target)
    st.session_state["proposal"] = {"key": key, "analysis": analysis, "plan": plan}
    st.session_state.pop("outcome", None)

proposal = st.session_state.get("proposal")
if not proposal or proposal["key"] != key:
    st.stop()

st.subheader("2. Profiler agent's analysis")
with st.expander("Read the full analysis"):
    st.markdown(proposal["analysis"])

plan = proposal["plan"]
st.subheader("3. Review and approve the cleaning plan")
st.write(plan.summary)

drop_cols = st.multiselect(
    "Columns to drop",
    options=[c for c in df.columns if c != target],
    default=plan.drop_columns,
)
remove_dups = st.checkbox(
    "Remove duplicate rows",
    value=plan.drop_duplicates,
    help="If your data has no ID column, identical rows may be different real records.",
)

edited_plan = CleaningPlan(
    drop_columns=drop_cols,
    impute_median=plan.impute_median,
    impute_mode=plan.impute_mode,
    drop_duplicates=remove_dups,
    summary=plan.summary,
)

if st.button("Approve and train models"):
    try:
        with st.spinner("Cleaning data, training models, running the Critic..."):
            clean_df, results, report = execute(df, target, edited_plan)
        st.session_state["outcome"] = {
            "clean_df": clean_df,
            "results": results,
            "report": report,
        }
    except Exception as e:
        st.error(f"Something went wrong: {e}")

outcome = st.session_state.get("outcome")
if outcome:
    st.subheader("4. Model results")
    table = pd.DataFrame(outcome["results"]).T
    st.dataframe(table)
    st.bar_chart(table[["cv_accuracy", "test_accuracy"]], stack=False)

    st.subheader("5. Critic's verdict")
    report = outcome["report"]
    if report["passed"]:
        st.success(f"Critic passed. Best model: {report['best_model']}")
    else:
        st.error("Critic found problems. Do not trust the scores above until these are fixed:")
    for issue in report["issues"]:
        st.warning(issue)
    for note in report["notes"]:
        st.info(note)
        perm = report.get("permutation")
    if perm:
        st.caption(
            f"Permutation test ({perm['n_permutations']} shuffles): real score "
            f"{perm['real_score']} vs shuffled average {perm['shuffled_mean']} "
            f"(p = {perm['p_value']})"
        )

    st.download_button(
        "Download cleaned data (before imputation)",
        outcome["clean_df"].to_csv(index=False),
        file_name="clean_data.csv",
        mime="text/csv",
    )