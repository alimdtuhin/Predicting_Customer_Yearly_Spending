import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from spending.data import F, ROOT, UNITS
from spending.predict import RUNS, contributions, load, predict

st.set_page_config(page_title="Customer Spending Explorer",layout="wide")
st.title("Customer Spending Explorer")
run = st.sidebar.selectbox("Experiment", RUNS.keys())
view = st.sidebar.radio("View", ["Estimate spending","Experiment results"])
try:
    model, manifest = load(run)
except (FileNotFoundError, ValueError):
    st.error("Recover this checkpoint from the project directory.")
    st.code(f"python -m spending.train --run {run}")
    st.stop()

folder = ROOT / "runs" / run
st.caption(f"{run} · {len(manifest['train'])} training customers · {len(manifest['test'])} test customers")
if view == "Experiment results":
    st.header("Held-out performance")
    metrics = json.loads((folder/"metrics.json").read_text())
    st.dataframe(pd.DataFrame({k:metrics[k] for k in ["model","baseline"]}).rename(index={"MAE":"MAE ($)","MSE":"MSE ($²)","RMSE":"RMSE ($)"}))
    st.image(str(folder/"figures/05-evaluation.png"))
    st.subheader("Fitted coefficients")
    st.caption("Standardized slopes measure dollars per training standard deviation. Intercepts are in dollars.")
    st.dataframe(pd.read_csv(folder/"coefficients.csv"))
    st.stop()

example = json.loads((ROOT/"examples/customer.json").read_text())
def reset():
    for key in list(st.session_state):
        if key.startswith(("profile_", "scenario_")) or key in ("saved","compare"):
            del st.session_state[key]

def fields(prefix, initial):
    values = {}
    for f,u in zip(F,UNITS):
        low,high = manifest["ranges"][f]
        values[f] = st.number_input(f"{f} ({u}s)", value=float(initial[f]),min_value=0.,key=prefix+f)
        if not low <= values[f] <= high:
            st.warning(f"{f} falls outside the training range of {low:.2f}–{high:.2f} {u}s.")
    return values

left,right = st.columns(2,gap="large")
with left:
    st.subheader("Customer profile")
    values = fields("profile_",example)
    if st.button("Estimate spending",type="primary"):
        try:
            predict(model, values)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        st.session_state.saved = values
        for f in F:
            st.session_state.pop("scenario_"+f,None)
    st.button("Reset",on_click=reset)

first = st.session_state.get("saved",example)
estimate = predict(model,first)
with right:
    st.metric("Estimated yearly spending",f"${estimate:,.2f}")
    counts, edges = map(np.array,manifest["histogram"])
    fig, ax = plt.subplots(figsize=(6,3))
    ax.stairs(counts,edges,fill=True,color="#97bfbb")
    ax.axvline(estimate,color="#953e25",label="Estimate")
    ax.legend()
    ax.set(xlabel="Yearly spending ($)",ylabel="Training customers")
    st.pyplot(fig)
    plt.close(fig)
if st.checkbox("Compare scenarios",key="compare"):
    a,b = st.columns(2)
    with a:
        st.subheader("Original profile")
        st.table(pd.Series(first,name="Original"))
    with b:
        st.subheader("Edited profile")
        second = fields("scenario_",first)
    try:
        revised = predict(model,second)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    change = contributions(model,first,second)
    np.testing.assert_allclose(change.sum(),revised-estimate,atol=1e-8)
    st.metric("Scenario estimate",f"${revised:,.2f}",f"${revised-estimate:+,.2f} model estimate")
    fig,ax = plt.subplots(figsize=(7,2.5),layout="constrained")
    ax.barh(F,change,color="#36807c")
    ax.set_xlabel("Contribution to estimated yearly spending change ($)")
    st.pyplot(fig)
    plt.close(fig)
