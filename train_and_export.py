"""
Train the final models with the tuned parameters from the notebook and export
everything the Streamlit app needs into ./artifacts.

Run once before the demo:   python train_and_export.py
(takes ~1-2 minutes; the app itself then loads instantly)
"""
import json
import logging
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
for name in ["cmdstanpy", "prophet", "prophet.plot"]:
    logging.getLogger(name).disabled = True
from prophet import Prophet  # noqa: E402

DATA = "daily_datacentre_water_2023_2026.csv"
OUT = "artifacts"
os.makedirs(OUT, exist_ok=True)

TEST_START = pd.Timestamp("2025-11-01")
FORECAST_END = "2030-12-31"
COLS = {"US": "us_total_water_million_l", "India": "india_dc_total_water_million_l"}

# Tuned parameters (from the notebook, Sections 7, 10, 18-20)
SARIMA = {"US": ((0, 1, 1), (1, 1, 0, 12)), "India": ((1, 1, 0), (0, 1, 0, 12))}
HW_DAMPED = {"US": True, "India": False}
PROPHET = {"US": (0.01, "multiplicative"), "India": (0.1, "multiplicative")}
XGB = {"US": dict(max_depth=3, learning_rate=0.03, n_estimators=200),
       "India": dict(max_depth=2, learning_rate=0.1, n_estimators=200)}
LSTM = {"US": (30, 64), "India": (30, 32)}


def evaluate(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAPE": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)}


df = pd.read_csv(DATA, parse_dates=["date"]).sort_values("date")
ORIGIN = df["date"].min()


def fourier_terms(index, period=365.25, K=3):
    t = (index - pd.Timestamp("2023-01-01")).days.values
    return pd.DataFrame({f"{f}{k}": fn(2 * np.pi * k * t / period)
                         for k in range(1, K + 1) for f, fn in [("sin", np.sin), ("cos", np.cos)]}, index=index)


def make_features(index):
    X = fourier_terms(index).copy()
    X["day_of_week"] = index.dayofweek
    X["month"] = index.month
    X["day_of_year"] = index.dayofyear
    X["is_weekend"] = (index.dayofweek >= 5).astype(int)
    return X


def tidx(index):
    return ((index - ORIGIN).days.values).reshape(-1, 1)


def fit_prophet(s, cps, mode):
    m = Prophet(changepoint_prior_scale=cps, seasonality_mode=mode,
                yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    m.fit(pd.DataFrame({"ds": s.index, "y": s.values}))
    return m


def fit_xgb(s, params):
    trend = LinearRegression().fit(tidx(s.index), s.values)
    model = XGBRegressor(objective="reg:squarederror", subsample=0.9, colsample_bytree=0.9,
                         random_state=42, **params)
    model.fit(make_features(s.index), s.values - trend.predict(tidx(s.index)))
    return lambda idx: pd.Series(trend.predict(tidx(idx)) + model.predict(make_features(idx)), index=idx)


def fit_lstm_predict(s, window, units, index):
    import tensorflow as tf
    from tensorflow import keras
    tf.keras.utils.set_random_seed(42)
    trend = LinearRegression().fit(tidx(s.index), s.values)
    resid = s.values - trend.predict(tidx(s.index))
    scaler = MinMaxScaler().fit(resid.reshape(-1, 1))
    sc = scaler.transform(resid.reshape(-1, 1)).ravel()
    X = np.array([sc[i - window:i] for i in range(window, len(sc))])[..., None]
    y = sc[window:]
    model = keras.Sequential([keras.layers.Input(shape=(window, 1)), keras.layers.LSTM(units), keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.Adam(0.001), loss="mse")
    model.fit(X, y, epochs=100, batch_size=32, validation_split=0.1, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])
    vals, preds = list(sc[-window:]), []
    for _ in range(len(index)):
        p = model.predict(np.array(vals[-window:])[None, :, None], verbose=0)[0, 0]
        preds.append(p); vals.append(p)
    r = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).ravel()
    return pd.Series(trend.predict(tidx(index)) + r, index=index)


test_daily, test_monthly, future_daily, future_monthly = [], [], [], []
metrics_rows = []

for region, col in COLS.items():
    print(f"== {region}")
    s = df.set_index("date")[col].asfreq("D").interpolate()
    train, test = s[s.index < TEST_START], s[s.index >= TEST_START]
    monthly = s.resample("MS").mean()
    m_train, m_test = monthly.iloc[:-12], monthly.iloc[-12:]
    future_idx_d = pd.date_range(s.index[-1] + pd.Timedelta(days=1), FORECAST_END, freq="D")
    future_idx_m = pd.date_range(monthly.index[-1] + pd.offsets.MonthBegin(1), "2030-12-01", freq="MS")

    # ---------- Phase 2 classical (monthly)
    m_preds = {"Seasonal-naive": monthly.shift(12).loc[m_test.index]}
    hw = ExponentialSmoothing(m_train, trend="add", damped_trend=HW_DAMPED[region], seasonal="add",
                              seasonal_periods=12, initialization_method="estimated").fit(optimized=True)
    m_preds["Holt-Winters"] = hw.forecast(12)
    order, sorder = SARIMA[region]
    sar = SARIMAX(m_train, order=order, seasonal_order=sorder,
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    m_preds["SARIMA"] = sar.forecast(12)
    for name, p in m_preds.items():
        metrics_rows.append({"Region": region, "Model": name, "Type": "Classical", "Level": "Monthly", **evaluate(m_test, p)})

    # ---------- Daily models on the test period
    d_preds = {"Seasonal-naive": s.shift(365).loc[test.index]}
    X = fourier_terms(s.index)
    dhr = SARIMAX(train, exog=X.loc[train.index], order=(1, 1, 1), seasonal_order=(1, 0, 1, 7),
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    d_preds["SARIMAX + Fourier"] = pd.Series(dhr.forecast(len(test), exog=X.loc[test.index]).values, index=test.index)
    pm = fit_prophet(train, *PROPHET[region])
    pf = pm.predict(pd.DataFrame({"ds": test.index})).set_index("ds")
    d_preds["Prophet"] = pf["yhat"]
    d_preds["XGBoost"] = fit_xgb(train, XGB[region])(test.index)
    print("   training LSTM ...")
    d_preds["LSTM"] = fit_lstm_predict(train, *LSTM[region], test.index)

    for name, p in d_preds.items():
        typ = "Classical" if name in ["Seasonal-naive", "SARIMAX + Fourier"] else "Advanced"
        metrics_rows.append({"Region": region, "Model": name, "Type": typ, "Level": "Daily", **evaluate(test, p)})
        if name != "Seasonal-naive":
            mp = p.resample("MS").mean().loc[m_test.index]
            m_preds[f"{name} (daily→monthly)"] = mp
            metrics_rows.append({"Region": region, "Model": f"{name} (daily→monthly)", "Type": typ,
                                 "Level": "Monthly", **evaluate(m_test, mp)})

    td = pd.DataFrame(d_preds); td["Actual"] = test
    td["Prophet_lower"], td["Prophet_upper"] = pf["yhat_lower"], pf["yhat_upper"]
    test_daily.append(td.assign(Region=region).rename_axis("date").reset_index())
    tm = pd.DataFrame(m_preds); tm["Actual"] = m_test
    test_monthly.append(tm.assign(Region=region).rename_axis("date").reset_index())

    # ---------- Future forecasts (fit on all data)
    pm_full = fit_prophet(s, *PROPHET[region])
    pff = pm_full.predict(pd.DataFrame({"ds": future_idx_d})).set_index("ds")
    future_daily.append(pd.DataFrame({"date": future_idx_d, "Region": region, "Prophet": pff["yhat"].values,
                                      "Prophet_lower": pff["yhat_lower"].values, "Prophet_upper": pff["yhat_upper"].values}))

    sar_full = SARIMAX(monthly, order=order, seasonal_order=sorder,
                       enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    sf = sar_full.get_forecast(len(future_idx_m)); ci = sf.conf_int()
    hw_full = ExponentialSmoothing(monthly, trend="add", damped_trend=HW_DAMPED[region], seasonal="add",
                                   seasonal_periods=12, initialization_method="estimated").fit(optimized=True)
    pfm = pff.resample("MS").mean()
    future_monthly.append(pd.DataFrame({
        "date": future_idx_m, "Region": region,
        "SARIMA": sf.predicted_mean.values, "SARIMA_lower": ci.iloc[:, 0].clip(lower=0).values, "SARIMA_upper": ci.iloc[:, 1].values,
        "Holt-Winters": hw_full.forecast(len(future_idx_m)).values,
        "Prophet": pfm["yhat"].reindex(future_idx_m).values,
        "Prophet_lower": pfm["yhat_lower"].reindex(future_idx_m).values,
        "Prophet_upper": pfm["yhat_upper"].reindex(future_idx_m).values,
    }))

pd.DataFrame(metrics_rows).to_csv(f"{OUT}/metrics.csv", index=False)
pd.concat(test_daily).to_csv(f"{OUT}/test_daily.csv", index=False)
pd.concat(test_monthly).to_csv(f"{OUT}/test_monthly.csv", index=False)
pd.concat(future_daily).to_csv(f"{OUT}/future_daily.csv", index=False)
pd.concat(future_monthly).to_csv(f"{OUT}/future_monthly.csv", index=False)
json.dump({"test_start": str(TEST_START.date()), "sarima": {k: [list(v[0]), list(v[1])] for k, v in SARIMA.items()},
           "prophet": PROPHET, "xgb": XGB, "lstm": LSTM}, open(f"{OUT}/params.json", "w"), indent=2)

print("\nMonthly results:")
mt = pd.DataFrame(metrics_rows)
print(mt[mt.Level == "Monthly"].sort_values(["Region", "MAE"])[["Region", "Model", "MAE", "MAPE"]].round(2).to_string(index=False))
print("\nArtifacts written to ./artifacts")
