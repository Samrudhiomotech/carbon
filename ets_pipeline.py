"""
ets_pipeline.py - shared helpers for the EU ETS speculation-detection model.
Imported by train_model.py (training) and app.py (dashboard / scoring).
"""
import numpy as np
import pandas as pd

EPISODE_B = ("2008-01-01", "2009-06-30")   # VAT carousel fraud
EPISODE_C = ("2018-02-01", "2018-08-31")   # MSR-reform bubble
SET_A = ["f2", "f3", "f4", "f5", "basis"]
SET_B = ["f2", "f3", "f4", "f5", "basis", "f1"]
FEATURE_LABELS = {
    "f1": "f1 non-compliance ratio",
    "f2": "f2 price-fundamental deviation",
    "f3": "f3 volume spike",
    "f4": "f4 price momentum",
    "f5": "f5 off-deadline intensity",
    "basis": "auction-futures basis",
}
F2_FULL_COLS = ["ln_eua", "ln_ttf", "ln_coal", "de_power_final", "hdd_eu27", "balance"]
F2_RED_COLS = ["ln_eua", "ln_coal", "de_power_final", "hdd_eu27", "balance"]


def load_master(path):
    df = pd.read_excel(path, sheet_name="MASTER_WEEKLY", header=2)
    df["week_end"] = pd.to_datetime(df["week_end"])
    return df.sort_values("week_end").reset_index(drop=True)


def add_regression_inputs(df):
    d = df.copy()
    d["ln_eua"] = np.log(d["eua_price"])
    d["ln_ttf"] = np.log(d["ttf_gas"].where(d["ttf_gas"] > 0))
    # NOTE: coal is USD here (no EUR/USD series in the workbook) - see README
    d["ln_coal"] = np.log(d["api2_coal_usd"].where(d["api2_coal_usd"] > 0))
    d["basis"] = d["auction_price"] / d["eua_price"] - 1
    return d


def in_range(s, a, b):
    return (s >= pd.Timestamp(a)) & (s <= pd.Timestamp(b))


def minmax_apply(x, lo, hi):
    return np.clip((np.asarray(x, float) - lo) / (hi - lo), 0, 1)


def score_iforest(model, X, mm):
    raw = -model.score_samples(X)          # higher = more anomalous
    return minmax_apply(raw, *mm)


def score_autoenc(model, X, mm):
    X = np.asarray(X, float)
    err = ((model.predict(X) - X) ** 2).mean(axis=1)
    return minmax_apply(err, *mm)
