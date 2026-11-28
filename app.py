"""EU ETS speculation-detection dashboard.  Run:  streamlit run app.py"""
import json, os
import numpy as np, pandas as pd, joblib
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from ets_pipeline import *

HERE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="EU ETS Speculation Monitor", layout="wide")
AMBER, NAVY, RED = "#e08a00", "#1f3b73", "#c0392b"


@st.cache_data
def load():
    d = os.path.join(HERE, "data")
    sc = pd.read_csv(f"{d}/scores.csv", parse_dates=["week_end"])
    ft = pd.read_csv(f"{d}/features.csv", parse_dates=["week_end"])
    sh = pd.read_csv(f"{d}/shap_values_A.csv", parse_dates=["week_end"])
    rep = json.load(open(f"{d}/training_report.json"))
    return sc, ft, sh, rep


@st.cache_resource
def load_bundle():
    return joblib.load(os.path.join(HERE, "models", "eu_ets_model_bundle.joblib"))


scores, feats, shap_df, report = load()
bundle = load_bundle()

# ------------------------------------------------------------------ sidebar
st.sidebar.title("Controls")
level = st.sidebar.radio("Alert threshold", ["Top 10% of weeks", "Top 5% of weeks"], index=0)
q = 0.90 if level.startswith("Top 10") else 0.95
thr = float(scores["composite"].quantile(q))
yrs = (int(scores.week_end.dt.year.min()), int(scores.week_end.dt.year.max()))
y0, y1 = st.sidebar.slider("Years", yrs[0], yrs[1], yrs)
show_ep = st.sidebar.checkbox("Shade validation episodes", True)
scores["alert"] = scores["composite"] > thr
view = scores[(scores.week_end.dt.year >= y0) & (scores.week_end.dt.year <= y1)]
st.sidebar.metric("Threshold (composite)", f"{thr:.3f}")
st.sidebar.metric("Weeks flagged", int(view["alert"].sum()))
st.sidebar.caption("Composite = mean of Isolation Forest and autoencoder scores (0-1), Set A "
                   "(f2, f3, f4, f5, auction-futures basis).")

st.title("EU ETS Speculation-Detection Monitor")
st.caption("Anomaly scores on weekly EUA data. A high score means a week looks unusual versus normal history - "
           "it is a screening signal, not proof of speculation.")
t1, t2, t3, t4, t5 = st.tabs(["Timeline", "Alert detail", "Feature monitor", "Score a custom week", "Model report"])

# ------------------------------------------------------------------ timeline
with t1:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=view.week_end, y=view.eua_price, name="EUA price", line=dict(color=NAVY)), 1, 1)
    fig.add_trace(go.Scatter(x=view.week_end, y=view.composite, name="Composite score",
                             line=dict(color="#555", width=1)), 2, 1)
    a = view[view.alert]
    fig.add_trace(go.Scatter(x=a.week_end, y=a.eua_price, mode="markers", name="Flagged week",
                             marker=dict(color=AMBER, size=7)), 1, 1)
    fig.add_trace(go.Scatter(x=a.week_end, y=a.composite, mode="markers", showlegend=False,
                             marker=dict(color=AMBER, size=7)), 2, 1)
    fig.add_hline(y=thr, line=dict(color=RED, dash="dash"), row=2, col=1,
                  annotation_text=f"threshold {thr:.2f}")
    if show_ep:
        for rng, lab in [(EPISODE_B, "B: VAT fraud"), (EPISODE_C, "C: MSR bubble")]:
            fig.add_vrect(x0=rng[0], x1=rng[1], fillcolor=RED, opacity=0.12, line_width=0,
                          annotation_text=lab, annotation_position="top left")
    fig.update_yaxes(title_text="EUR / tCO2", row=1, col=1)
    fig.update_yaxes(title_text="score (0-1)", row=2, col=1)
    fig.update_layout(height=620, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.06))
    st.plotly_chart(fig, width="stretch")
    st.markdown("**Flagged weeks**")
    tbl = view[view.alert][["week_end", "eua_price", "iforest_A", "autoenc_A", "composite"]].copy()
    tbl["week_end"] = tbl["week_end"].dt.date
    st.dataframe(tbl.sort_values("composite", ascending=False).round(3), width="stretch", hide_index=True)

# ------------------------------------------------------------------ alert detail
with t2:
    flagged = scores[scores.alert & scores.composite.notna()].sort_values("week_end")
    if flagged.empty:
        st.info("No flagged weeks at this threshold.")
    else:
        opts = flagged.week_end.dt.date.tolist()
        wk = st.selectbox("Flagged week", opts, index=len(opts) - 1 if False else int(np.argmax(flagged.composite.values)))
        row = shap_df[shap_df.week_end.dt.date == wk]
        srow = scores[scores.week_end.dt.date == wk].iloc[0]
        frow = feats[feats.week_end.dt.date == wk].iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Composite score", f"{srow.composite:.3f}")
        c2.metric("EUA price", f"{srow.eua_price:.2f} EUR")
        c3.metric("Isolation Forest / Autoencoder", f"{srow.iforest_A:.2f} / {srow.autoenc_A:.2f}")
        if not row.empty:
            vals = row.iloc[0][[f"shap_{f}" for f in SET_A]].values.astype(float)
            z = [frow[f"z_{f}"] for f in SET_A]
            order = np.argsort(vals)
            fig = go.Figure(go.Bar(
                x=vals[order], y=[f"{FEATURE_LABELS[SET_A[i]]} (z={z[i]:+.1f})" for i in order], orientation="h",
                marker_color=[AMBER if v > 0 else NAVY for v in vals[order]]))
            fig.update_layout(title="SHAP contribution to anomaly score (amber = pushes toward anomalous)",
                              height=360, margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig, width="stretch")
        if srow.get("inputs_imputed", False):
            st.warning("This week uses imputed balance / HDD inputs (2026 data not yet published).")

# ------------------------------------------------------------------ feature monitor
with t3:
    fsel = st.selectbox("Feature", ["f2", "f3", "f4", "f5", "basis", "f1"],
                        format_func=lambda k: FEATURE_LABELS[k])
    fv = feats[(feats.week_end.dt.year >= y0) & (feats.week_end.dt.year <= y1)]
    col = f"z_{fsel}"
    fig = go.Figure(go.Scatter(x=fv.week_end, y=fv[col], line=dict(color=NAVY, width=1)))
    for lvl in (-2, 2):
        fig.add_hline(y=lvl, line=dict(color=RED, dash="dot"))
    m = fv.merge(scores[["week_end", "alert"]], on="week_end")
    m = m[m.alert & m[col].notna()]
    fig.add_trace(go.Scatter(x=m.week_end, y=m[col], mode="markers", marker=dict(color=AMBER, size=6), name="flagged week"))
    fig.update_layout(height=420, yaxis_title="z-score vs training window", margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")
    last = feats.dropna(subset=[col]).iloc[-1]
    st.caption(f"Latest value ({last.week_end.date()}): z = {last[col]:+.2f}. "
               "Dotted lines mark +/-2 standard deviations of the normal training window.")

# ------------------------------------------------------------------ custom week (uses the joblib models)
with t4:
    st.write("Score a hypothetical week with the saved models (`eu_ets_model_bundle.joblib`). "
             "Enter **z-scores** (standard deviations from the normal training window).")
    cols = st.columns(5)
    inp = {}
    defaults = {"f2": 0.0, "f3": 0.0, "f4": 0.0, "f5": 0.0, "basis": 0.0}
    for c, f in zip(cols, SET_A):
        inp[f] = c.number_input(FEATURE_LABELS[f], -6.0, 8.0, defaults[f], 0.25, key=f"in_{f}")
    X = np.array([[inp[f] for f in SET_A]])
    s_if = float(score_iforest(bundle["iforest_A"], X, bundle["minmax"]["iforest_A"])[0])
    s_ae = float(score_autoenc(bundle["autoenc_A"], X, bundle["minmax"]["autoenc_A"])[0])
    comp = (s_if + s_ae) / 2
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Isolation Forest", f"{s_if:.3f}"); c2.metric("Autoencoder", f"{s_ae:.3f}")
    c3.metric("Composite", f"{comp:.3f}")
    c4.metric("Verdict", "FLAGGED" if comp > thr else "normal")

# ------------------------------------------------------------------ report
with t5:
    st.subheader("Validation episodes (composite score, Set A)")
    rows = []
    for k, lab in [("episode_A_phase1", "A: Phase I Apr-Jun 2006 (price-only mini-run)"),
                   ("episode_B", "B: VAT carousel fraud, Jan 2008-Jun 2009"),
                   ("episode_C", "C: MSR bubble, Feb-Aug 2018")]:
        e = report[k]
        rows.append({"Episode": lab, "Weeks": e["weeks"], "Mean inside": round(e["mean_inside"], 3),
                     "Mean outside": round(e["mean_outside"], 3), "Share flagged (top 10%)": f"{e['share_flagged']:.0%}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.subheader("GARCH(1,1) with composite score in the variance equation")
    g = report["garch"]["with_composite"]["gamma_composite"]
    st.write(f"Composite coefficient = {g['coef']:.3f} (SE {g['se']:.3f}, p = {g['p']:.2f}); "
             f"likelihood-ratio test vs plain GARCH: p = {report['garch']['LR_p']:.2f}.")
    st.subheader("Robustness - overlap of flagged weeks with the base run")
    st.dataframe(pd.DataFrame(report["robustness"]).T, width="stretch")
    st.image(os.path.join(HERE, "charts", "validation_chart.png"), caption="Validation chart")
