# EnvIprint — Data Centre Water Forecasting Dashboard

## Setup (one time)
    pip install -r requirements.txt

## Run
    python train_and_export.py   # trains final models, writes ./artifacts (~2 min). Already done — skip unless data changes.
    streamlit run app.py         # opens http://localhost:8501

## Pages
- Dashboard — KPIs, history + 2030 forecast, annual totals, seasonality
- Forecasts — backtest vs actual (model toggles), future forecast with intervals, predict any date
- Model Performance — classical vs advanced comparison (MAE / RMSE / MAPE)
- Insights — direct vs indirect water, excess above benchmark, anomalies
- Data Explorer — decomposition, ADF test, raw data
