# EU ETS speculation-detection model

Trained on `MASTER_WEEKLY` from EUETS_Master_Data_23_Sep_26.xlsx (following the MODEL_STEPS sheet).

## Run
    pip install -r requirements.txt
    streamlit run app.py                                   # dashboard
    python train_model.py EUETS_Master_Data_23_Sep_26.xlsx # retrain (set OUT_DIR=. to write here)

## Load the models
    import joblib
    b = joblib.load("models/eu_ets_model_bundle.joblib")   # everything in one file
    b["iforest_A"], b["autoenc_A"], b["f2_reduced_model"], b["zparams"], b["minmax"], b["thresholds"]

Separate files in `models/`: iforest_A/B, autoenc_A/B, f2_regressions, scalers_thresholds.
Set A = f2, f3, f4, f5, auction-futures basis (2008-2026). Set B = Set A + f1 (2018-2026).
Inputs to the models are z-scores (see `zparams`); scores are min-max scaled with `minmax`.

## Known deviations from MODEL_STEPS
- Coal is in USD (step 0.2 needs an ECB EUR/USD series that was not available here).
- Autoencoder is scikit-learn MLPRegressor (n-3-n, tanh, 200 epochs), not Keras/PyTorch.
- Auction-futures basis is blank before 2012: set to 0 (neutral z-score) for Set A.
- Set B training window = Jan 2018-Dec 2020 excluding Feb-Aug 2018 (only period with f1 and outside the episode),
  so 2021+ is out-of-sample. f1 and f2_full are z-scored on that window.
- 2026 weeks lack EEA balance / Eurostat HDD: balance carried forward, HDD = month-of-year mean
  (`inputs_imputed` = True in scores.csv).
- Investing.com price robustness check (step 3.3) not run.
- GARCH variance regressor uses a custom likelihood (arch package has no variance regressors); composite lagged 1 week.
- RAW licensed sheets are NOT included; data/*.csv are derived outputs - check licence before publishing.
