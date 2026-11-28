"""
train_model.py - trains the EU ETS speculation-detection models from the master workbook
and exports joblib files, features.csv, scores.csv, SHAP outputs and charts.

Usage:  python train_model.py EUETS_Master_Data_23_Sep_26.xlsx
"""
import sys, os, json, warnings
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import shap
from statsmodels.tools.numdiff import approx_hess
from ets_pipeline import *

warnings.filterwarnings("ignore")
XLSX = sys.argv[1] if len(sys.argv) > 1 else "EUETS_Master_Data_23_Sep_26.xlsx"
OUT = os.environ.get("OUT_DIR", "outputs")
os.makedirs(f"{OUT}/models", exist_ok=True)
os.makedirs(f"{OUT}/data", exist_ok=True)
os.makedirs(f"{OUT}/charts", exist_ok=True)
report = {}

# ---------------------------------------------------------------- 0 load
raw = load_master(XLSX)
df = add_regression_inputs(raw)
# 2026 has no EEA balance / Eurostat HDD yet: carry last annual balance forward and use the
# 2008-2025 month-of-year mean for HDD so recent weeks can still be scored (flagged in output).
_late = df["week_end"] >= "2026-01-01"
df["inputs_imputed"] = _late & (df["balance"].isna() | df["hdd_eu27"].isna())
df["balance"] = df["balance"].ffill()
_m = df["week_end"].dt.month
_hm = df[df["week_end"] < "2026-01-01"].groupby(_m)["hdd_eu27"].mean()
df.loc[df["hdd_eu27"].isna() & _late, "hdd_eu27"] = _m[df["hdd_eu27"].isna() & _late].map(_hm)
train_ok = ~(df["holiday_week"].astype(bool) | df["stopgap_2015"].astype(bool))
print(f"rows loaded {len(df)}, training frame {train_ok.sum()}")
report["rows"] = len(df); report["training_rows"] = int(train_ok.sum())

# ---------------------------------------------------------------- 1.2 f2
excl_2018 = in_range(df["week_end"], *EPISODE_C)

def fit_f2(cols, start):
    m = train_ok & ~excl_2018 & (df["week_end"] >= start) & df[cols].notna().all(axis=1)
    X, y = df.loc[m, cols[1:]], df.loc[m, "ln_eua"]
    mdl = make_pipeline(StandardScaler(), LinearRegression()).fit(X, y)
    return mdl, int(m.sum()), float(mdl.score(X, y))

f2_full, n_full, r2_full = fit_f2(F2_FULL_COLS, pd.Timestamp("2017-10-01"))
f2_red, n_red, r2_red = fit_f2(F2_RED_COLS, pd.Timestamp("2008-01-01"))
print(f"f2 full: n={n_full} R2={r2_full:.3f} | reduced: n={n_red} R2={r2_red:.3f}")
report["f2_full"] = {"n": n_full, "r2": r2_full}; report["f2_reduced"] = {"n": n_red, "r2": r2_red}

df["f2_full"] = np.nan
ok = df[F2_FULL_COLS[1:]].notna().all(axis=1)
df.loc[ok, "f2_full"] = df.loc[ok, "ln_eua"] - f2_full.predict(df.loc[ok, F2_FULL_COLS[1:]])
df["f2"] = np.nan
ok = df[F2_RED_COLS[1:]].notna().all(axis=1)
df.loc[ok, "f2"] = df.loc[ok, "ln_eua"] - f2_red.predict(df.loc[ok, F2_RED_COLS[1:]])

df["f1"] = df["f1_noncompliance"]; df["f3"] = df["f3_volume_spike"]
df["f4"] = df["f4_momentum"];      df["f5"] = df["f5_offdeadline"]

# ---------------------------------------------------------------- 1.7 standardise
epB = in_range(df["week_end"], *EPISODE_B); epC = in_range(df["week_end"], *EPISODE_C)
win_A = train_ok & ~epB & ~epC & (df["week_end"] <= "2017-12-31")                 # 2009-07..2017-12
win_B = train_ok & ~epC & (df["week_end"] >= "2018-01-01") & (df["week_end"] <= "2020-12-31")
zparams = {}
for f in ["f2", "f3", "f4", "f5", "basis"]:
    s = df.loc[win_A, f].dropna(); zparams[f] = (float(s.mean()), float(s.std()))
for f in ["f1", "f2_full"]:
    s = df.loc[win_B, f].dropna(); zparams[f] = (float(s.mean()), float(s.std()))
for f, (mu, sd) in zparams.items():
    df[f"z_{f}"] = (df[f] - mu) / sd
df.loc[df["basis"].isna(), "z_basis"] = 0.0     # pre-2012 (no auctions): neutral value
zA, zB = [f"z_{f}" for f in SET_A], [f"z_{f}" for f in SET_B]
df["usable_A"] = df[zA].notna().all(axis=1); df["usable_B"] = df[zB].notna().all(axis=1)
print("usable weeks  A:", df.usable_A.sum(), " B:", df.usable_B.sum())

# ---------------------------------------------------------------- 2 models
def fit_iforest(X):
    return IsolationForest(contamination=0.1, random_state=42, n_estimators=300).fit(X)

def fit_ae(X):
    n = X.shape[1]
    return MLPRegressor(hidden_layer_sizes=(3,), activation="tanh", solver="adam", max_iter=200,
                        learning_rate_init=0.01, random_state=42, n_iter_no_change=1000, tol=0).fit(X, X)

def run_set(tag, cols, usable, win, data=df):
    tr = data[usable & win]; al = data[usable]
    iso, ae = fit_iforest(tr[cols].values), fit_ae(tr[cols].values)
    r_iso = -iso.score_samples(al[cols].values)
    r_ae = ((ae.predict(al[cols].values) - al[cols].values) ** 2).mean(axis=1)
    mm_iso, mm_ae = (r_iso.min(), r_iso.max()), (r_ae.min(), r_ae.max())
    s_iso, s_ae = minmax_apply(r_iso, *mm_iso), minmax_apply(r_ae, *mm_ae)
    comp = (s_iso + s_ae) / 2
    out = pd.DataFrame({"week_end": al["week_end"].values, f"iforest_{tag}": s_iso,
                        f"autoenc_{tag}": s_ae, f"composite_{tag}": comp})
    return dict(iso=iso, ae=ae, mm_iso=mm_iso, mm_ae=mm_ae, n_train=len(tr)), out

modA, scA = run_set("A", zA, df.usable_A, win_A)
modB, scB = run_set("B", zB, df.usable_B, win_B)
print("train rows A/B:", modA["n_train"], modB["n_train"], "| AE loss A/B:",
      round(modA["ae"].loss_, 4), round(modB["ae"].loss_, 4))
report["train_rows_A"], report["train_rows_B"] = modA["n_train"], modB["n_train"]

scores = df[["week_end", "eua_price", "eua_price_adj", "holiday_week", "stopgap_2015", "inputs_imputed"]].merge(
    scA, on="week_end", how="left").merge(scB, on="week_end", how="left")
scores["composite"] = scores["composite_A"]            # primary = Set A (2008-2026)
thr90 = float(scores["composite"].quantile(0.90)); thr95 = float(scores["composite"].quantile(0.95))
scores["flag"] = scores["composite"] > thr90
scores["flag_top5"] = scores["composite"] > thr95
thrB = float(scores["composite_B"].quantile(0.90)); scores["flag_B"] = scores["composite_B"] > thrB
scores[["week_end", "iforest_A", "autoenc_A", "composite", "flag"]].rename(
    columns={"iforest_A": "iforest", "autoenc_A": "autoenc"})  # (simple view)
report["threshold_p90"], report["threshold_p95"] = thr90, thr95
print(f"flagged A: {scores.flag.sum()} of {scores.composite.notna().sum()} (p90={thr90:.3f})")

# ---------------------------------------------------------------- 3 validation
def episode_stats(rng, col="composite", flag="flag"):
    m = in_range(scores["week_end"], *rng) & scores[col].notna()
    o = ~in_range(scores["week_end"], *rng) & scores[col].notna()
    return dict(weeks=int(m.sum()), mean_inside=float(scores.loc[m, col].mean()),
                mean_outside=float(scores.loc[o, col].mean()),
                share_flagged=float(scores.loc[m, flag].mean()))
report["episode_B"] = episode_stats(EPISODE_B)
report["episode_C"] = episode_stats(EPISODE_C)
report["episode_C_setB"] = episode_stats(EPISODE_C, "composite_B", "flag_B")
print("Episode B:", report["episode_B"]); print("Episode C:", report["episode_C"])
print("Episode C (Set B):", report["episode_C_setB"])

# Episode A - Phase I mini run (price-only features)
ph = pd.read_excel(XLSX, sheet_name="CLEAN_EUA_PHASE1", header=2)
ph["date"] = pd.to_datetime(ph["date"]); ph = ph.set_index("date")["dec06"].astype(float).dropna()
lr = np.log(ph).diff().dropna()
wk = pd.DataFrame({"rv": lr.pow(2).resample("W-FRI").sum().pow(0.5),
                   "px": ph.resample("W-FRI").last()}).dropna()
wk["f4"] = np.log(wk["px"]).diff(4); wk = wk.dropna()
Xp = ((wk[["f4", "rv"]] - wk[["f4", "rv"]].mean()) / wk[["f4", "rv"]].std()).values
ip = IsolationForest(contamination=0.1, random_state=42).fit(Xp)
wk["score"] = minmax_apply(-ip.score_samples(Xp), *(lambda r: (r.min(), r.max()))(-ip.score_samples(Xp)))
wk["flag"] = wk["score"] > wk["score"].quantile(0.9)
mA = (wk.index >= "2006-04-01") & (wk.index <= "2006-06-30")
report["episode_A_phase1"] = dict(weeks=int(mA.sum()), mean_inside=float(wk.loc[mA, "score"].mean()),
                                  mean_outside=float(wk.loc[~mA, "score"].mean()),
                                  share_flagged=float(wk.loc[mA, "flag"].mean()))
print("Episode A:", report["episode_A_phase1"])
wk.reset_index().rename(columns={"date": "week_end"}).to_csv(f"{OUT}/data/phase1_episode_scores.csv", index=False)

# 3.2 chart
fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax[0].plot(scores.week_end, scores.eua_price, color="#1f3b73", lw=1.2); ax[0].set_ylabel("EUA price (EUR/t)")
ax[1].plot(scores.week_end, scores.composite, color="#444", lw=0.9)
fl = scores[scores.flag]; ax[1].scatter(fl.week_end, fl.composite, color="#e08a00", s=14, zorder=3, label="flagged (top 10%)")
ax[1].axhline(thr90, color="#c0392b", ls="--", lw=1, label=f"90th pct = {thr90:.2f}")
for a in ax:
    for rng, lab in [(EPISODE_B, "B: VAT fraud"), (EPISODE_C, "C: MSR bubble")]:
        a.axvspan(pd.Timestamp(rng[0]), pd.Timestamp(rng[1]), color="#f5b7b1", alpha=0.35)
ax[0].text(pd.Timestamp("2008-03-01"), ax[0].get_ylim()[1] * 0.9, "B", fontsize=11)
ax[0].text(pd.Timestamp("2018-03-01"), ax[0].get_ylim()[1] * 0.9, "C", fontsize=11)
ax[1].set_ylabel("Composite anomaly score"); ax[1].legend(loc="upper left")
plt.tight_layout(); plt.savefig(f"{OUT}/charts/validation_chart.png", dpi=140); plt.close()

# 3.3 robustness: (i) price c1, (ii) holiday weeks included
def robustness(price_col=None, keep_holiday=False):
    d = raw.copy()
    if price_col:
        d["eua_price"] = d[price_col]
    d = add_regression_inputs(d)
    tok = ~d["stopgap_2015"].astype(bool) if keep_holiday else ~(d["holiday_week"].astype(bool) | d["stopgap_2015"].astype(bool))
    ex = in_range(d["week_end"], *EPISODE_C)
    m = tok & ~ex & (d["week_end"] >= "2008-01-01") & d[F2_RED_COLS].notna().all(axis=1)
    mdl = make_pipeline(StandardScaler(), LinearRegression()).fit(d.loc[m, F2_RED_COLS[1:]], d.loc[m, "ln_eua"])
    d["f2"] = np.nan; ok = d[F2_RED_COLS[1:]].notna().all(axis=1)
    d.loc[ok, "f2"] = d.loc[ok, "ln_eua"] - mdl.predict(d.loc[ok, F2_RED_COLS[1:]])
    d["f3"], d["f4"], d["f5"] = d["f3_volume_spike"], d["f4_momentum"], d["f5_offdeadline"]
    w = tok & ~in_range(d["week_end"], *EPISODE_B) & ~in_range(d["week_end"], *EPISODE_C) & (d["week_end"] <= "2017-12-31")
    for f in ["f2", "f3", "f4", "f5", "basis"]:
        s = d.loc[w, f].dropna(); d[f"z_{f}"] = (d[f] - s.mean()) / s.std()
    d.loc[d["basis"].isna(), "z_basis"] = 0.0
    u = d[zA].notna().all(axis=1)
    _, o = run_set("A", zA, u, w, data=d)
    o["flag"] = o["composite_A"] > o["composite_A"].quantile(0.9)
    return o.set_index("week_end")["flag"]

base = scores.set_index("week_end")["flag"].dropna()
rob = {}
for name, kw in {"price_c1": dict(price_col="eua_price_c1"), "holiday_weeks_included": dict(keep_holiday=True)}.items():
    fl2 = robustness(**kw).reindex(base.index).fillna(False)
    both = int((base & fl2).sum())
    rob[name] = dict(flagged_base=int(base.sum()), flagged_alt=int(fl2.sum()), overlap=both,
                     jaccard=round(both / max(1, int((base | fl2).sum())), 3),
                     episode_B_share=float(fl2[in_range(fl2.index.to_series(), *EPISODE_B)].mean()),
                     episode_C_share=float(fl2[in_range(fl2.index.to_series(), *EPISODE_C)].mean()))
report["robustness"] = rob; print("Robustness:", json.dumps(rob, indent=1))

# ---------------------------------------------------------------- 4 SHAP (Isolation Forest, Set A)
al = df[df.usable_A].reset_index(drop=True)
XA = al[zA].values
expl = shap.TreeExplainer(modA["iso"])
sv = -expl.shap_values(XA)                     # sign flipped: positive = pushes toward ANOMALY
base_val = -float(np.ravel(expl.expected_value)[0])
shap_df = pd.DataFrame(sv, columns=[f"shap_{f}" for f in SET_A]); shap_df.insert(0, "week_end", al["week_end"])
shap_df.to_csv(f"{OUT}/data/shap_values_A.csv", index=False)
fmask = scores.set_index("week_end").loc[al["week_end"], "flag"].values
names = [FEATURE_LABELS[f] for f in SET_A]
plt.figure(); shap.summary_plot(sv[fmask], XA[fmask], feature_names=names, show=False)
plt.tight_layout(); plt.savefig(f"{OUT}/charts/shap_summary_flagged.png", dpi=140, bbox_inches="tight"); plt.close()

def waterfall(rng, name):
    sub = scores[in_range(scores["week_end"], *rng) & scores.flag]
    if sub.empty: return None
    wkd = sub.sort_values("composite").iloc[-1]["week_end"]
    i = int(np.where(al["week_end"] == wkd)[0][0])
    shap.plots.waterfall(shap.Explanation(values=sv[i], base_values=base_val, data=XA[i], feature_names=names), show=False)
    plt.tight_layout(); plt.savefig(f"{OUT}/charts/shap_waterfall_{name}.png", dpi=140, bbox_inches="tight"); plt.close()
    return str(wkd.date())
report["waterfall_weeks"] = {"2008_09": waterfall(("2008-01-01", "2009-06-30"), "2008_09"),
                             "2018": waterfall(EPISODE_C, "2018"),
                             "2021_22": waterfall(("2021-01-01", "2022-12-31"), "2021_22")}
mean_abs = pd.Series(np.abs(sv[fmask]).mean(axis=0), index=SET_A).sort_values(ascending=False)
report["shap_mean_abs_flagged"] = mean_abs.round(4).to_dict()
for nm, rng in [("2008_09", ("2008-01-01", "2009-06-30")), ("2018", EPISODE_C)]:
    mk = in_range(al["week_end"], *rng).values & fmask
    if mk.any(): report[f"shap_top_{nm}"] = pd.Series(np.abs(sv[mk]).mean(0), index=SET_A).sort_values(ascending=False).round(4).to_dict()
print("SHAP mean |value| on flagged weeks:", report["shap_mean_abs_flagged"])

# ---------------------------------------------------------------- 5 GARCH(1,1) with composite in the variance equation
g = scores.copy(); g["ret"] = 100 * np.log(g["eua_price_adj"]).diff()
g["x"] = g["composite"].shift(1)                          # composite known at start of week
g = g.dropna(subset=["ret", "x"]).reset_index(drop=True)
r, x = g["ret"].values - g["ret"].mean(), g["x"].values

def nll(p, use_x):
    w, a, b = p[:3]; gam = p[3] if use_x else 0.0
    s2 = np.empty(len(r)); s2[0] = r.var(); ll = 0.0
    for t in range(1, len(r)):
        s2[t] = max(w + a * r[t - 1] ** 2 + b * s2[t - 1] + gam * x[t], 1e-8)
    return 0.5 * np.sum(np.log(2 * np.pi * s2) + r ** 2 / s2)

def fit_g(use_x):
    p0 = [0.5, 0.1, 0.8] + ([0.5] if use_x else [])
    bnd = [(1e-6, None), (0, 1), (0, 1)] + ([(None, None)] if use_x else [])
    res = minimize(nll, p0, args=(use_x,), method="L-BFGS-B", bounds=bnd)
    H = approx_hess(res.x, lambda p: nll(p, use_x)); se = np.sqrt(np.clip(np.diag(np.linalg.pinv(H)), 0, None))
    return res, se
from scipy import stats
r0, se0 = fit_g(False); r1, se1 = fit_g(True)
pn = ["omega", "alpha", "beta", "gamma_composite"]
tab = {"baseline": {pn[i]: dict(coef=float(r0.x[i]), se=float(se0[i])) for i in range(3)},
       "with_composite": {pn[i]: dict(coef=float(r1.x[i]), se=float(se1[i]),
                                      p=float(2 * (1 - stats.norm.cdf(abs(r1.x[i] / se1[i]))) if se1[i] > 0 else np.nan)) for i in range(4)}}
tab["loglik_baseline"], tab["loglik_with_composite"] = float(-r0.fun), float(-r1.fun)
tab["LR_stat"] = float(2 * (r0.fun - r1.fun)); tab["LR_p"] = float(1 - stats.chi2.cdf(tab["LR_stat"], 1))
tab["n_weeks"] = len(r); report["garch"] = tab
print("GARCH:", json.dumps(tab, indent=1))

# ---------------------------------------------------------------- export
feat_cols = ["week_end", "eua_price", "f1", "f2", "f2_full", "f3", "f4", "f5", "basis",
             "z_f1", "z_f2", "z_f2_full", "z_f3", "z_f4", "z_f5", "z_basis",
             "usable_A", "usable_B", "inputs_imputed", "holiday_week", "stopgap_2015"]
df[feat_cols].to_csv(f"{OUT}/data/features.csv", index=False)
scores.to_csv(f"{OUT}/data/scores.csv", index=False)

bundle = dict(
    version="1.0", set_A=SET_A, set_B=SET_B, zparams=zparams,
    f2_full_model=f2_full, f2_reduced_model=f2_red, f2_full_cols=F2_FULL_COLS, f2_red_cols=F2_RED_COLS,
    iforest_A=modA["iso"], autoenc_A=modA["ae"], iforest_B=modB["iso"], autoenc_B=modB["ae"],
    minmax=dict(iforest_A=modA["mm_iso"], autoenc_A=modA["mm_ae"], iforest_B=modB["mm_iso"], autoenc_B=modB["mm_ae"]),
    thresholds=dict(p90_A=thr90, p95_A=thr95, p90_B=thrB), shap_base_value_A=base_val)
joblib.dump(bundle, f"{OUT}/models/eu_ets_model_bundle.joblib", compress=3)
for k in ["iforest_A", "autoenc_A", "iforest_B", "autoenc_B"]:
    joblib.dump(bundle[k], f"{OUT}/models/{k}.joblib", compress=3)
joblib.dump(dict(f2_full=f2_full, f2_reduced=f2_red), f"{OUT}/models/f2_regressions.joblib", compress=3)
joblib.dump(dict(zparams=zparams, minmax=bundle["minmax"], thresholds=bundle["thresholds"]),
            f"{OUT}/models/scalers_thresholds.joblib", compress=3)
json.dump(report, open(f"{OUT}/data/training_report.json", "w"), indent=2, default=str)
print("DONE")
