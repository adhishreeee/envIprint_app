"""
EnvIprint — Data Centre Water Consumption Forecasting Dashboard
Run:  streamlit run app.py
(run `python train_and_export.py` once first to create ./artifacts)
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

st.set_page_config(page_title="EnvIprint — Data Centre Water Footprint", page_icon="🌍", layout="wide")

# ---------------------------------------------------------------- styling
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
[data-testid="stSidebar"] {background-color: #12151C; border-right: 1px solid #232833;}
.card {background:#171B23; border:1px solid #232833; border-radius:10px; padding:16px 18px;}
.kpi-label {color:#8A93A6; font-size:0.78rem; text-transform:uppercase; letter-spacing:.06em;}
.kpi-value {font-size:1.7rem; font-weight:700; margin-top:4px;}
.kpi-sub {font-size:0.82rem; margin-top:2px;}
.up {color:#27AE60;} .down {color:#EB5757;} .muted {color:#8A93A6;}
.badge {display:inline-block; padding:3px 10px; border-radius:6px; font-size:0.78rem; font-weight:600;
        background:rgba(39,174,96,.15); color:#27AE60; border:1px solid rgba(39,174,96,.35);}
h1, h2, h3 {letter-spacing:-.01em;}
.page-sub {color:#8A93A6; margin-top:-10px; margin-bottom:18px;}
</style>
""", unsafe_allow_html=True)

COLORS = {
    "Actual": "#E6E9EF", "Prophet": "#2F80ED", "SARIMA": "#F2994A", "Holt-Winters": "#9B51E0",
    "XGBoost": "#27AE60", "LSTM": "#EB5757", "SARIMAX + Fourier": "#56CCF2", "Seasonal-naive": "#828282",
}
COLS = {"US": "us_total_water_million_l", "India": "india_dc_total_water_million_l"}
UNIT = "Million litres/day"


def style_fig(fig, height=420, title=None):
    fig.update_layout(template="plotly_dark", height=height, title=title,
                      paper_bgcolor="#171B23", plot_bgcolor="#171B23",
                      margin=dict(l=50, r=20, t=50 if title else 20, b=70),
                      legend=dict(orientation="h", yanchor="top", y=-0.12, x=0),
                      hovermode="x unified", font=dict(color="#E6E9EF"))
    fig.update_xaxes(gridcolor="#232833"); fig.update_yaxes(gridcolor="#232833")
    return fig


def kpi(col, label, value, sub="", cls="muted"):
    col.markdown(f'<div class="card"><div class="kpi-label">{label}</div>'
                 f'<div class="kpi-value">{value}</div><div class="kpi-sub {cls}">{sub}</div></div>',
                 unsafe_allow_html=True)


# ---------------------------------------------------------------- data
@st.cache_data
def load():
    if not os.path.exists("artifacts/metrics.csv"):
        return None
    d = lambda f: pd.read_csv(f"artifacts/{f}", parse_dates=["date"])
    return dict(raw=pd.read_csv("daily_datacentre_water_2023_2026.csv", parse_dates=["date"]).sort_values("date"),
                metrics=pd.read_csv("artifacts/metrics.csv"), test_daily=d("test_daily.csv"),
                test_monthly=d("test_monthly.csv"), future_daily=d("future_daily.csv"),
                future_monthly=d("future_monthly.csv"))


data = load()
if data is None:
    st.error("Artifacts not found. Run `python train_and_export.py` first, then reload this page.")
    st.stop()
raw, metrics = data["raw"], data["metrics"]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🌍 EnvIprint")
    st.caption("Environmental Footprint of Data Centres")
    page = st.radio("Navigation", ["Dashboard", "Forecasts", "Model Performance", "Insights", "Data Explorer"],
                    label_visibility="collapsed")
    st.divider()
    st.markdown("**Filters**")
    region = st.selectbox("Region", ["India", "US"])
    st.divider()
    st.caption("CSET369 Time Series Analysis · Phase 3")

series = raw.set_index("date")[COLS[region]].asfreq("D").interpolate()
monthly = series.resample("MS").mean()
fd = data["future_daily"].query("Region == @region").set_index("date")
fm = data["future_monthly"].query("Region == @region").set_index("date")
mreg = metrics.query("Region == @region")
best = mreg.query("Level == 'Monthly'").sort_values("MAE").iloc[0]

# ================================================================ DASHBOARD
if page == "Dashboard":
    st.title("Dashboard")
    st.markdown(f'<div class="page-sub">{region} data centre water consumption — overview</div>', unsafe_allow_html=True)

    last365 = series.iloc[-365:].mean(); prev365 = series.iloc[-730:-365].mean()
    yoy = (last365 / prev365 - 1) * 100
    f2030 = fd.loc["2030", "Prophet"].mean()
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Avg daily use (last 12 m)", f"{last365:,.0f}", f"{UNIT}")
    kpi(c2, "Year-on-year change", f"{yoy:+.1f}%", "vs previous 12 months", "up" if yoy > 0 else "down")
    kpi(c3, "Projected 2030 avg", f"{f2030:,.0f}", f"{(f2030 / last365 - 1) * 100:+.0f}% vs today (Prophet)", "up")
    kpi(c4, "Best model", best["Model"].replace(" (daily→monthly)", ""), f"MAPE {best['MAPE']:.2f}% · MAE {best['MAE']:.1f}")
    st.write("")

    fig = go.Figure()
    fig.add_scatter(x=series.index, y=series, name="Daily", line=dict(color="#4F5B70", width=1))
    fig.add_scatter(x=series.index, y=series.rolling(30, min_periods=15).mean(), name="30-day average",
                    line=dict(color=COLORS["Prophet"], width=2.5))
    fig.add_scatter(x=fd.index, y=fd["Prophet"], name="Forecast (Prophet)",
                    line=dict(color=COLORS["SARIMA"], width=1.5, dash="dash"))
    st.plotly_chart(style_fig(fig, 430, "Historical consumption and forecast to 2030"), width="stretch")

    a, b = st.columns(2)
    ann = fd["Prophet"].resample("YS").sum() / 1000
    ann = ann.loc["2027":"2030"]
    fig = go.Figure(go.Bar(x=ann.index.year.astype(str), y=ann.values, marker_color=COLORS["Prophet"],
                           text=[f"{v:,.0f}" for v in ann.values], textposition="outside"))
    a.plotly_chart(style_fig(fig, 340, "Projected annual total (billion litres)"), width="stretch")

    seas = series.groupby(series.index.month).mean()
    fig = go.Figure(go.Bar(x=pd.to_datetime(seas.index, format="%m").strftime("%b"), y=seas.values,
                           marker_color=["#F2994A" if v == seas.max() else "#2F80ED" for v in seas.values]))
    b.plotly_chart(style_fig(fig, 340, "Average consumption by month (seasonality)"), width="stretch")

# ================================================================ FORECASTS
elif page == "Forecasts":
    st.title("Forecast Analysis")
    st.markdown('<div class="page-sub">Model forecasts vs actuals, and future projections with confidence intervals</div>',
                unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Test period (backtest)", "Future forecast", "Predict a date"])

    with tab1:
        td = data["test_daily"].query("Region == @region").set_index("date")
        tm = data["test_monthly"].query("Region == @region").set_index("date")
        c1, c2 = st.columns([3, 1])
        level = c2.radio("Granularity", ["Monthly", "Daily"], horizontal=True)
        if level == "Daily":
            options = ["Prophet", "SARIMAX + Fourier", "XGBoost", "LSTM", "Seasonal-naive"]
            frame = td
        else:
            options = ["Prophet", "SARIMA", "Holt-Winters", "XGBoost", "LSTM", "Seasonal-naive"]
            frame = tm.rename(columns=lambda c: c.replace(" (daily→monthly)", ""))
        chosen = c1.multiselect("Series toggles", options, default=["Prophet", "SARIMA" if level == "Monthly" else "SARIMAX + Fourier", "LSTM"])
        show_ci = level == "Daily" and "Prophet" in chosen and st.checkbox("Show Prophet confidence band", True)

        fig = go.Figure()
        if show_ci:
            fig.add_scatter(x=td.index, y=td["Prophet_upper"], line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=td.index, y=td["Prophet_lower"], fill="tonexty", fillcolor="rgba(47,128,237,0.18)",
                            line=dict(width=0), name="Prophet 80% interval", hoverinfo="skip")
        fig.add_scatter(x=frame.index, y=frame["Actual"], name="Actual", mode="lines+markers" if level == "Monthly" else "lines",
                        line=dict(color=COLORS["Actual"], width=2.5 if level == "Monthly" else 1.2))
        for m in chosen:
            fig.add_scatter(x=frame.index, y=frame[m], name=m, mode="lines+markers" if level == "Monthly" else "lines",
                            line=dict(color=COLORS[m], width=2, dash="solid" if m == "Prophet" else "dash"))
        lvl = "Monthly" if level == "Monthly" else "Daily"
        acc = mreg.query("Level == @lvl & Model.str.startswith('Prophet')", engine="python").iloc[0]
        c1.markdown(f'<span class="badge">Prophet accuracy: {100 - acc["MAPE"]:.1f}% (MAPE {acc["MAPE"]:.2f}%)</span>',
                    unsafe_allow_html=True)
        st.plotly_chart(style_fig(fig, 470, f"{level} forecast vs actual · Nov 2025 – Oct 2026 ({region})"),
                        width="stretch")

    with tab2:
        c1, c2 = st.columns([3, 1])
        horizon = c2.selectbox("Forecast horizon", ["Next 3 months", "Next 12 months", "To 2028", "To 2030"], index=1)
        end = {"Next 3 months": fm.index[2], "Next 12 months": fm.index[11],
               "To 2028": pd.Timestamp("2028-12-01"), "To 2030": pd.Timestamp("2030-12-01")}[horizon]
        models = c1.multiselect("Models", ["Prophet", "SARIMA", "Holt-Winters"], default=["Prophet", "SARIMA"])
        ci = st.checkbox("Show confidence intervals", True)
        f = fm.loc[:end]
        hist = monthly.iloc[-24:]
        fig = go.Figure()
        fig.add_scatter(x=hist.index, y=hist, name="Actual (monthly avg)", mode="lines+markers",
                        line=dict(color=COLORS["Actual"], width=2.5))
        for m in models:
            if ci and m in ["Prophet", "SARIMA"]:
                rgb = "47,128,237" if m == "Prophet" else "242,153,74"
                fig.add_scatter(x=f.index, y=f[f"{m}_upper"], line=dict(width=0), showlegend=False, hoverinfo="skip")
                fig.add_scatter(x=f.index, y=f[f"{m}_lower"], fill="tonexty", fillcolor=f"rgba({rgb},0.15)",
                                line=dict(width=0), name=f"{m} interval", hoverinfo="skip")
            fig.add_scatter(x=f.index, y=f[m], name=m, mode="lines", line=dict(color=COLORS[m], width=2.2, dash="dash"))
        fig.add_vline(x=monthly.index[-1], line_dash="dot", line_color="#8A93A6")
        st.plotly_chart(style_fig(fig, 470, f"Monthly forecast · {horizon} ({region})"), width="stretch")

        tbl = f[models].copy(); tbl.index = tbl.index.strftime("%b %Y")
        st.dataframe(tbl.round(1), width="stretch", height=260)
        st.download_button("⬇ Export forecast (CSV)", f.to_csv().encode(), f"{region.lower()}_forecast.csv", "text/csv")

    with tab3:
        st.markdown("Pick any future date to get the predicted daily water consumption (Prophet, best model).")
        c1, c2 = st.columns([1, 2])
        day = c1.date_input("Date", value=fd.index[30].date(), min_value=fd.index[0].date(), max_value=fd.index[-1].date())
        row = fd.loc[pd.Timestamp(day)]
        same_last_year = series.get(pd.Timestamp(day) - pd.DateOffset(years=1))
        with c2:
            k1, k2, k3 = st.columns(3)
            kpi(k1, "Predicted", f"{row['Prophet']:,.1f}", UNIT)
            kpi(k2, "80% interval", f"{row['Prophet_lower']:,.0f} – {row['Prophet_upper']:,.0f}", UNIT)
            if same_last_year is not None and not np.isnan(same_last_year):
                ch = (row["Prophet"] / same_last_year - 1) * 100
                kpi(k3, "Vs same day last year", f"{ch:+.1f}%", f"actual then: {same_last_year:,.0f}", "up" if ch > 0 else "down")
            else:
                kpi(k3, "Day of week", pd.Timestamp(day).strftime("%A"), "")
        win = fd.loc[pd.Timestamp(day) - pd.Timedelta(days=45): pd.Timestamp(day) + pd.Timedelta(days=45)]
        fig = go.Figure()
        fig.add_scatter(x=win.index, y=win["Prophet_upper"], line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=win.index, y=win["Prophet_lower"], fill="tonexty", fillcolor="rgba(47,128,237,0.18)",
                        line=dict(width=0), name="80% interval")
        fig.add_scatter(x=win.index, y=win["Prophet"], name="Prophet", line=dict(color=COLORS["Prophet"], width=2))
        fig.add_scatter(x=[pd.Timestamp(day)], y=[row["Prophet"]], mode="markers", name="Selected date",
                        marker=dict(size=13, color="#F2994A", line=dict(color="white", width=1.5)))
        st.plotly_chart(style_fig(fig, 360, "±45 days around the selected date"), width="stretch")

# ================================================================ MODEL PERFORMANCE
elif page == "Model Performance":
    st.title("Model Performance")
    st.markdown('<div class="page-sub">Classical (Phase 2) vs advanced (Phase 3) models on the same test period</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1])
    level = c1.radio("Evaluation level", ["Monthly", "Daily"], horizontal=True)
    metric = c2.radio("Rank by", ["MAE", "RMSE", "MAPE"], horizontal=True)

    t = mreg.query("Level == @level").copy()
    t["Model"] = t["Model"].str.replace(" (daily→monthly)", "", regex=False)
    t = t.sort_values(metric)
    w = t.iloc[0]
    k1, k2, k3 = st.columns(3)
    kpi(k1, "Best model", w["Model"], w["Type"])
    kpi(k2, f"Best {metric}", f"{w[metric]:.2f}{'%' if metric == 'MAPE' else ''}", "")
    base = t.query("Model == 'Seasonal-naive'")[metric].iloc[0]
    kpi(k3, "Improvement vs baseline", f"{(1 - w[metric] / base) * 100:.0f}%", f"baseline {metric}: {base:.2f}", "up")
    st.write("")

    tt = t.sort_values(metric, ascending=False)
    fig = go.Figure(go.Bar(y=tt["Model"], x=tt[metric], orientation="h",
                           marker_color=["#2F80ED" if x == "Advanced" else "#F2994A" for x in tt["Type"]],
                           text=[f"{v:.2f}" for v in tt[metric]], textposition="outside"))
    fig.update_layout(showlegend=False)
    st.plotly_chart(style_fig(fig, 380, f"{metric} by model ({region}, {level.lower()}) · blue = advanced, orange = classical"),
                    width="stretch")
    st.dataframe(t[["Model", "Type", "MAE", "RMSE", "MAPE"]].round(2).reset_index(drop=True), width="stretch")

    with st.expander("Why does performance differ?"):
        st.markdown("""
- **Prophet** matches the data's structure (trend + yearly + weekly seasonality) and chose *multiplicative* seasonality, so it captures seasonal swings that grow with the level.
- **SARIMA** is the best classical model but learns from only 37 monthly points (~2 cycles).
- **XGBoost** needs detrending (trees can't extrapolate); a straight-line trend fits India well but not the curved US growth.
- **LSTM** has too little data for a neural network, and its 358-day recursive forecast accumulates errors.
""")

# ================================================================ INSIGHTS
elif page == "Insights":
    st.title("Insights")
    st.markdown('<div class="page-sub">What the data says about data centre water use</div>', unsafe_allow_html=True)
    r = raw.assign(year=raw["date"].dt.year, month=raw["date"].dt.month)

    st.subheader("Direct (cooling) vs indirect (power generation) water — US")
    sh = r.groupby("year")[["us_direct_water_million_l", "us_indirect_water_million_l"]].sum()
    pct = sh.div(sh.sum(axis=1), axis=0) * 100
    fig = go.Figure()
    fig.add_bar(x=pct.index.astype(str), y=pct["us_direct_water_million_l"], name="Direct %", marker_color="#2F80ED")
    fig.add_bar(x=pct.index.astype(str), y=pct["us_indirect_water_million_l"], name="Indirect %", marker_color="#4F5B70")
    fig.update_layout(barmode="stack")
    a, b = st.columns([2, 1])
    a.plotly_chart(style_fig(fig, 340), width="stretch")
    b.markdown(f"""<div class="card"><div class="kpi-label">Indirect share</div>
<div class="kpi-value">{pct['us_indirect_water_million_l'].min():.0f}–{pct['us_indirect_water_million_l'].max():.0f}%</div>
<div class="kpi-sub muted">Most water is used by power plants, not on site. Less water-intensive electricity matters more than cooling efficiency alone.
Direct share is rising: {pct['us_direct_water_million_l'].iloc[0]:.1f}% → {pct['us_direct_water_million_l'].iloc[-1]:.1f}%.</div></div>""",
               unsafe_allow_html=True)

    st.subheader("Excess cooling water above the efficiency benchmark — US")
    ex_y = r.groupby("year")["us_excess_direct_water_pct"].mean()
    ex_m = r.groupby("month")[["us_excess_direct_water_pct", "us_fleet_tmax_c_synthetic"]].mean()
    a, b = st.columns(2)
    fig = go.Figure(go.Bar(x=ex_y.index.astype(str), y=ex_y.values, marker_color="#EB5757",
                           text=[f"{v:.0f}%" for v in ex_y.values], textposition="outside"))
    a.plotly_chart(style_fig(fig, 340, "Average excess above benchmark by year (%)"), width="stretch")
    fig = go.Figure()
    fig.add_bar(x=pd.to_datetime(ex_m.index, format="%m").strftime("%b"), y=ex_m["us_excess_direct_water_pct"],
                name="Excess %", marker_color="#EB5757", opacity=0.75)
    fig.add_scatter(x=pd.to_datetime(ex_m.index, format="%m").strftime("%b"), y=ex_m["us_fleet_tmax_c_synthetic"],
                    name="Max temp (°C)", yaxis="y2", line=dict(color="#F2C94C", width=2.5))
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="°C", showgrid=False))
    b.plotly_chart(style_fig(fig, 340, "Excess % vs temperature by month"), width="stretch")
    corr = raw["us_fleet_tmax_c_synthetic"].corr(raw["us_excess_direct_water_pct"])
    st.info(f"Excess grew from **{ex_y.iloc[0]:.0f}%** ({ex_y.index[0]}) to **{ex_y.iloc[-1]:.0f}%** ({ex_y.index[-1]}) and peaks in summer. "
            f"Daily correlation with temperature is only **r = {corr:.2f}**, so growth in load, not just heat, drives the excess.")

    st.subheader(f"Anomalies — test days the best model could not explain ({region})")
    td = data["test_daily"].query("Region == @region").set_index("date")
    err = td["Actual"] - td["Prophet"]
    anom = err[np.abs(err - err.mean()) > 3 * err.std()]
    fig = go.Figure()
    fig.add_scatter(x=td.index, y=td["Actual"], name="Actual", line=dict(color=COLORS["Actual"], width=1))
    fig.add_scatter(x=td.index, y=td["Prophet"], name="Prophet", line=dict(color=COLORS["Prophet"], width=1.5, dash="dash"))
    fig.add_scatter(x=anom.index, y=td.loc[anom.index, "Actual"], mode="markers", name=f"Anomaly ({len(anom)})",
                    marker=dict(color="#EB5757", size=10, symbol="x"))
    st.plotly_chart(style_fig(fig, 360), width="stretch")

# ================================================================ DATA EXPLORER
elif page == "Data Explorer":
    st.title("Data Explorer")
    st.markdown('<div class="page-sub">Raw dataset, decomposition and stationarity</div>', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "Observations", f"{len(raw):,}", "daily")
    kpi(k2, "Period", f"{raw['date'].min():%b %Y} – {raw['date'].max():%b %Y}", "")
    kpi(k3, "Variables", f"{raw.shape[1]}", "")
    kpi(k4, "Missing values", f"{int(raw.isna().sum().sum())}", "")
    st.write("")

    tab1, tab2, tab3 = st.tabs(["Decomposition", "Stationarity (ADF)", "Raw data"])
    with tab1:
        dec = seasonal_decompose(monthly, model="additive", period=12)
        for comp, name in [(dec.observed, "Observed"), (dec.trend, "Trend"), (dec.seasonal, "Seasonal"), (dec.resid, "Residual")]:
            fig = go.Figure(go.Scatter(x=comp.index, y=comp, line=dict(color="#2F80ED", width=2)))
            st.plotly_chart(style_fig(fig, 200, f"{name} ({region}, monthly)"), width="stretch")
    with tab2:
        rows = []
        for name, s in [("Daily level", series), ("Daily 1st difference", series.diff()),
                        ("Monthly level", monthly), ("Monthly 1st difference", monthly.diff())]:
            stat, p, *_ = adfuller(s.dropna(), autolag="AIC")
            rows.append({"Series": name, "ADF statistic": round(stat, 3), "p-value": round(p, 4),
                         "Result": "Stationary" if p < 0.05 else "Non-stationary"})
        st.dataframe(pd.DataFrame(rows), width="stretch")
        st.caption("H0: the series has a unit root. p < 0.05 → stationary. Level is non-stationary, first difference is stationary → d = 1.")
    with tab3:
        cols = st.multiselect("Columns", list(raw.columns), default=["date", "us_total_water_million_l",
                                                                     "india_dc_total_water_million_l", "us_fleet_tmax_c_synthetic"])
        st.dataframe(raw[cols], width="stretch", height=420)
        st.download_button("⬇ Download dataset", raw.to_csv(index=False).encode(), "dataset.csv", "text/csv")
