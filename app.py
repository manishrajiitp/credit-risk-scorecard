"""Streamlit demo. Run `python train.py` first, then `streamlit run app.py`."""
from pathlib import Path

import joblib
import pandas as pd
import shap
import streamlit as st

from common import TARGET, fairness_table, make_features, threshold_table

st.set_page_config(page_title="Credit risk scorecard", layout="wide")
st.title("Credit risk scorecard")
st.caption("A learning project on historical data. Not for real lending decisions.")

path = Path("artifacts/model.joblib")
if not path.exists():
    st.error("No model found. Run `python train.py` first.")
    st.stop()
bundle = joblib.load(path)  # only load a model file that you trained yourself
if bundle["synthetic"]:
    st.warning("Trained on synthetic test data. These numbers mean nothing.")

test = bundle["test"]
X = make_features(test)
model = bundle["models"][bundle["best"]]
p = model.predict_proba(X)[:, 1]

with st.sidebar:
    threshold = st.slider("Reject if default probability is at least", 0.02, 0.98,
                          float(bundle["threshold"]), 0.01)
    bad = st.number_input("Cost of approving a defaulter", 0.0, 100.0, 5.0)
    lost = st.number_input("Cost of rejecting a good applicant", 0.0, 100.0, 1.0)

table = threshold_table(test[TARGET], p, bad, lost)
row = table.loc[(table.threshold - threshold).abs().idxmin()]
a, b, c = st.columns(3)
a.metric("Approval rate", f"{row.approval_rate:.1%}")
b.metric("Defaulters caught", f"{row.recall_defaulters:.1%}")
c.metric("Cost per applicant", f"{row.cost_per_applicant:.3f}")

st.subheader("Cost of each threshold")
st.line_chart(table.set_index("threshold")["cost_per_applicant"])
st.caption("Held-out test data, for exploration. The default threshold was chosen on validation data.")

st.subheader("Fairness check")
st.dataframe(fairness_table(test, p, threshold).round(3), hide_index=True)

st.subheader("Why this applicant?")
i = int(st.number_input("Test applicant number", 0, len(test) - 1, 0))
one = X.iloc[[i]]
boost = bundle["models"]["gradient_boosting"]
prob = boost.predict_proba(one)[0, 1]
st.write(f"Gradient boosting default probability: **{prob:.1%}**, "
         f"decision at this threshold: **{'Reject' if prob >= threshold else 'Approve'}**")
values = shap.TreeExplainer(boost).shap_values(one)[0]
why = pd.DataFrame({"feature": one.columns, "value": one.iloc[0].values, "effect_on_log_odds": values})
why = why.reindex(why.effect_on_log_odds.abs().sort_values(ascending=False).index).head(8)
st.dataframe(why.round(3), hide_index=True)
st.caption("Positive effect pushes risk up; negative pushes it down. This shows model behaviour, not cause.")
