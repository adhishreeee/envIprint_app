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
from plotly.subplots import make_subplots
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

st.set_page_config(page_title="EnvIprint — Data Centre Water Footprint", page_icon="💧", layout="wide")

# ---------------------------------------------------------------- design tokens
C = dict(bg="#0B1120", card="#111A2E", card2="#0F172A", line="#1E2A44", text="#E2E8F0", muted="#8796B0",
         sky="#38BDF8", teal="#2DD4BF", violet="#A78BFA", amber="#FBBF24", coral="#FB7185", green="#34D399")
COLORS = {
    "Actual": "#F1F5F9", "Prophet": C["sky"], "SARIMA": C["amber"], "Holt-Winters": C["violet"],
    "XGBoost": C["green"], "LSTM": C["coral"], "SARIMAX + Fourier": C["teal"], "Seasonal-naive": "#94A3B8",
}
COLS = {"US": "us_total_water_million_l", "India": "india_dc_total_water_million_l"}
FLAGS = {"India": "🇮🇳", "US": "🇺🇸"}
UNIT = "Million litres/day"
PCFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


# ---------------------------------------------------------------- styling
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp {{font-family:'Inter',sans-serif;}}
.stApp {{background:
  radial-gradient(1200px 600px at 85% -10%, {rgba(C['violet'], .10)}, transparent 60%),
  radial-gradient(900px 500px at -10% 10%, {rgba(C['sky'], .10)}, transparent 60%), {C['bg']};}}
.block-container {{padding-top:1.4rem; padding-bottom:2.5rem; max-width:1400px;}}
header[data-testid="stHeader"] {{background:transparent;}}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {{background:linear-gradient(180deg,#0D1528 0%,#0A101E 100%); border-right:1px solid {C['line']};}}
.brand {{display:flex; align-items:center; gap:10px; margin:4px 0 2px;}}
.brand-logo {{width:40px; height:40px; border-radius:12px; display:grid; place-items:center; font-size:22px;
  background:linear-gradient(135deg,{C['sky']},{C['violet']}); box-shadow:0 6px 20px {rgba(C['sky'], .35)};}}
.brand-name {{font-size:1.35rem; font-weight:800; letter-spacing:-.02em;
  background:linear-gradient(90deg,{C['sky']},{C['teal']},{C['violet']}); -webkit-background-clip:text; color:transparent;}}
.brand-sub {{color:{C['muted']}; font-size:.75rem; margin:0 0 14px 50px; margin-top:-6px;}}
.side-label {{color:{C['muted']}; font-size:.7rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; margin:14px 0 6px;}}
[data-testid="stSidebar"] [role="radiogroup"] {{gap:4px;}}
[data-testid="stSidebar"] [role="radiogroup"] label {{width:100%; padding:9px 12px; border-radius:10px; margin:0;
  border:1px solid transparent; transition:all .18s ease; cursor:pointer;}}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{display:none;}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{background:{rgba(C['sky'], .08)}; border-color:{C['line']};}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
  background:linear-gradient(90deg,{rgba(C['sky'], .22)},{rgba(C['violet'], .14)}); border-color:{rgba(C['sky'], .45)};
  box-shadow:inset 3px 0 0 {C['sky']};}}
[data-testid="stSidebar"] [role="radiogroup"] label p {{font-size:.95rem; font-weight:500;}}
.side-foot {{color:{C['muted']}; font-size:.72rem; line-height:1.5; margin-top:18px; padding:10px 12px;
  border:1px dashed {C['line']}; border-radius:10px;}}

/* ---------- hero ---------- */
.hero {{position:relative; overflow:hidden; border-radius:20px; padding:26px 30px 46px; margin-bottom:22px;
  background:linear-gradient(120deg,#0E3A5C 0%,#123B7A 45%,#3B2A7A 100%); border:1px solid {rgba(C['sky'], .25)};
  box-shadow:0 20px 50px rgba(2,6,23,.55); animation:fadeUp .6s ease both;}}
.hero-eyebrow {{display:inline-flex; gap:8px; align-items:center; font-size:.72rem; font-weight:700; letter-spacing:.14em;
  text-transform:uppercase; color:#BAE6FD; background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.15);
  padding:4px 10px; border-radius:999px;}}
.hero-title {{font-size:2.1rem; font-weight:800; letter-spacing:-.03em; color:#fff; margin:10px 0 4px; line-height:1.15;}}
.hero-sub {{color:#C7D2FE; font-size:.98rem; max-width:760px;}}
.hero-chip {{position:absolute; top:22px; right:26px; font-size:.85rem; font-weight:600; color:#fff;
  background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.2); padding:6px 14px; border-radius:999px; backdrop-filter:blur(6px);}}
.hero svg {{position:absolute; left:0; bottom:-2px; width:200%; height:46px; animation:wave 14s linear infinite;}}
.hero svg.w2 {{animation-duration:9s; opacity:.55; bottom:-6px;}}
@keyframes wave {{from {{transform:translateX(0)}} to {{transform:translateX(-50%)}}}}
@keyframes fadeUp {{from {{opacity:0; transform:translateY(12px)}} to {{opacity:1; transform:none}}}}

/* ---------- KPI cards ---------- */
.kpi {{position:relative; overflow:hidden; background:linear-gradient(160deg,{C['card']} 0%,{C['card2']} 100%);
  border:1px solid {C['line']}; border-radius:16px; padding:16px 18px 12px; height:100%;
  transition:transform .2s ease, box-shadow .2s ease, border-color .2s ease; animation:fadeUp .55s ease both;}}
.kpi::before {{content:""; position:absolute; inset:0 0 auto 0; height:3px; background:linear-gradient(90deg,var(--a),transparent);}}
.kpi:hover {{transform:translateY(-4px); border-color:var(--a); box-shadow:0 14px 34px -10px var(--a);}}
.kpi-top {{display:flex; align-items:center; gap:10px;}}
.kpi-icon {{width:34px; height:34px; border-radius:10px; display:grid; place-items:center; font-size:17px;
  background:color-mix(in srgb, var(--a) 18%, transparent);}}
.kpi-label {{color:{C['muted']}; font-size:.72rem; font-weight:700; text-transform:uppercase; letter-spacing:.08em;}}
.kpi-value {{font-size:1.75rem; font-weight:800; margin-top:10px; letter-spacing:-.02em; color:{C['text']};}}
.kpi-sub {{font-size:.8rem; margin-top:2px; font-weight:500;}}
.kpi svg.spark {{display:block; width:100%; height:38px; margin-top:8px;}}
.up {{color:{C['green']};}} .down {{color:{C['coral']};}} .muted {{color:{C['muted']};}} .warn {{color:{C['amber']};}}

/* ---------- generic cards / sections ---------- */
.card {{background:linear-gradient(160deg,{C['card']},{C['card2']}); border:1px solid {C['line']}; border-radius:16px; padding:18px 20px;
  animation:fadeUp .55s ease both;}}
.section {{display:flex; align-items:center; gap:10px; margin:26px 0 10px; font-size:1.12rem; font-weight:700; color:{C['text']};}}
.section .dot {{width:10px; height:10px; border-radius:50%; background:var(--a,{C['sky']}); box-shadow:0 0 12px var(--a,{C['sky']});}}
.section .hint {{font-size:.8rem; font-weight:500; color:{C['muted']}; margin-left:auto;}}
.badge {{display:inline-block; padding:4px 12px; border-radius:999px; font-size:.78rem; font-weight:700;
  background:{rgba(C['green'], .14)}; color:{C['green']}; border:1px solid {rgba(C['green'], .35)};}}
.eq {{display:flex; align-items:center; gap:14px; padding:14px 16px; border-radius:14px; background:{rgba(C['sky'], .06)};
  border:1px solid {C['line']}; margin-bottom:10px; transition:background .2s;}}
.eq:hover {{background:{rgba(C['sky'], .12)};}}
.eq-ico {{font-size:28px;}} .eq-val {{font-size:1.35rem; font-weight:800; color:{C['text']};}} .eq-lbl {{font-size:.8rem; color:{C['muted']};}}

/* ---------- liquid gauge ---------- */
.liquid-wrap {{display:flex; flex-direction:column; align-items:center; gap:10px; padding:6px 0;}}
.liquid {{position:relative; width:168px; height:168px; border-radius:50%; overflow:hidden; background:{C['card2']};
  border:3px solid {rgba(C['sky'], .6)}; box-shadow:0 0 0 6px {rgba(C['sky'], .08)}, 0 0 40px {rgba(C['sky'], .25)};}}
.liquid-fill {{position:absolute; left:0; right:0; bottom:0; background:linear-gradient(180deg,{C['sky']},#0369A1);
  animation:rise 1.6s cubic-bezier(.2,.8,.2,1) both;}}
.liquid-fill::before, .liquid-fill::after {{content:""; position:absolute; width:340px; height:340px; left:50%; top:-322px;
  margin-left:-170px; border-radius:42%; background:{C['card2']}; animation:spin 7s linear infinite;}}
.liquid-fill::after {{border-radius:38%; background:{rgba(C['card2'], .5)}; animation-duration:11s;}}
.liquid-label {{position:absolute; inset:0; display:grid; place-items:center; text-align:center; z-index:2;
  font-weight:800; font-size:1.9rem; color:#fff; text-shadow:0 2px 10px rgba(0,0,0,.5);}}
.liquid-label small {{display:block; font-size:.68rem; font-weight:600; letter-spacing:.08em; opacity:.85;}}
@keyframes spin {{to {{transform:rotate(360deg)}}}}
@keyframes rise {{from {{height:0}}}}

/* ---------- podium ---------- */
.podium {{text-align:center; padding:18px 12px; border-radius:16px; border:1px solid {C['line']};
  background:linear-gradient(180deg,var(--pb),{C['card2']}); animation:fadeUp .6s ease both; transition:transform .2s;}}
.podium:hover {{transform:translateY(-4px);}}
.podium .medal {{font-size:2.2rem;}} .podium .name {{font-weight:800; font-size:1.05rem; margin-top:4px;}}
.podium .score {{font-size:1.5rem; font-weight:800; color:var(--pc); margin-top:6px;}}
.podium .type {{font-size:.75rem; color:{C['muted']}; text-transform:uppercase; letter-spacing:.08em;}}

/* ---------- widgets ---------- */
.stTabs [data-baseweb="tab-list"] {{gap:6px; background:{C['card2']}; padding:6px; border-radius:14px; border:1px solid {C['line']};}}
.stTabs [data-baseweb="tab"] {{height:40px; padding:0 16px; border-radius:10px; background:transparent;}}
.stTabs [aria-selected="true"] {{background:linear-gradient(90deg,{rgba(C['sky'], .25)},{rgba(C['violet'], .2)});}}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{display:none;}}
[data-testid="stPlotlyChart"] {{background:linear-gradient(160deg,{C['card']},{C['card2']}); border:1px solid {C['line']};
  border-radius:16px; padding:6px 6px 0; animation:fadeUp .6s ease both;}}
[data-testid="stDataFrame"] {{border-radius:12px; overflow:hidden; border:1px solid {C['line']};}}
.stDownloadButton button, .stButton button {{border-radius:10px; border:1px solid {rgba(C['sky'], .5)};
  background:linear-gradient(90deg,{rgba(C['sky'], .18)},{rgba(C['violet'], .18)}); font-weight:600; transition:all .2s;}}
.stDownloadButton button:hover, .stButton button:hover {{transform:translateY(-2px); box-shadow:0 8px 22px -8px {C['sky']};}}
[data-testid="stExpander"] {{border-radius:14px; border:1px solid {C['line']}; background:{C['card2']};}}
.foot {{text-align:center; color:{C['muted']}; font-size:.78rem; margin-top:36px; padding-top:16px; border-top:1px solid {C['line']};}}
</style>
""", unsafe_allow_html=True)

WAVE = ('<svg viewBox="0 0 1200 46" preserveAspectRatio="none" class="{cls}"><path fill="{fill}" d="M0 23 C150 0 300 46 450 23 '
        'S750 0 900 23 S1050 46 1200 23 L1200 46 L0 46Z M1200 23 C1350 0 1500 46 1650 23 S1950 0 2100 23 S2250 46 2400 23 '
        'L2400 46 L1200 46Z" transform="scale(.5 1)"/></svg>')


# ---------------------------------------------------------------- UI helpers
def hero(eyebrow, title, sub, region):
    st.markdown(
        f'<div class="hero"><span class="hero-eyebrow">💧 {eyebrow}</span>'
        f'<span class="hero-chip">{FLAGS[region]} {region}</span>'
        f'<div class="hero-title">{title}</div><div class="hero-sub">{sub}</div>'
        + WAVE.format(cls="w2", fill=rgba(C["sky"], .25)) + WAVE.format(cls="w1", fill=rgba(C["bg"], .9))
        + "</div>", unsafe_allow_html=True)


def section(title, hint="", accent=None):
    a = f' style="--a:{accent}"' if accent else ""
    h = f'<span class="hint">{hint}</span>' if hint else ""
    st.markdown(f'<div class="section"{a}><span class="dot"></span>{title}{h}</div>', unsafe_allow_html=True)


def sparkline(values, color, uid):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return ""
    lo, hi = v.min(), v.max()
    rng = hi - lo or 1
    xs = np.linspace(0, 200, len(v)); ys = 34 - (v - lo) / rng * 30
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    return (f'<svg class="spark" viewBox="0 0 200 38" preserveAspectRatio="none">'
            f'<defs><linearGradient id="g{uid}" x1="0" x2="0" y1="0" y2="1">'
            f'<stop offset="0" stop-color="{color}" stop-opacity=".45"/><stop offset="1" stop-color="{color}" stop-opacity="0"/>'
            f'</linearGradient></defs><polygon points="0,38 {pts} 200,38" fill="url(#g{uid})"/>'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" vector-effect="non-scaling-stroke"/>'
            f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="3" fill="{color}"/></svg>')


_kpi_n = [0]


def kpi(col, icon, label, value, sub="", cls="muted", accent=None, spark=None):
    _kpi_n[0] += 1
    a = accent or C["sky"]
    delay = (_kpi_n[0] % 4) * 0.07
    sp = sparkline(spark, a, _kpi_n[0]) if spark is not None else ""
    col.markdown(f'<div class="kpi" style="--a:{a}; animation-delay:{delay}s"><div class="kpi-top">'
                 f'<span class="kpi-icon">{icon}</span><span class="kpi-label">{label}</span></div>'
                 f'<div class="kpi-value">{value}</div><div class="kpi-sub {cls}">{sub}</div>{sp}</div>',
                 unsafe_allow_html=True)


def style_fig(fig, height=420, title=None, legend=True):
    fig.update_layout(
        template="plotly_dark", height=height,
        title=dict(text=title, font=dict(size=15, color=C["text"]), x=0.01, y=0.97) if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=50, r=20, t=56 if title else 24, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.0 if not title else 1.02, x=1, xanchor="right",
                    bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        showlegend=legend, hovermode="x unified", font=dict(family="Inter, sans-serif", color=C["text"]),
        hoverlabel=dict(bgcolor="#0F172A", bordercolor=C["sky"], font=dict(family="Inter", color=C["text"])),
        transition=dict(duration=500, easing="cubic-in-out"))
    fig.update_xaxes(gridcolor=rgba("#94A3B8", .08), zeroline=False, linecolor=C["line"])
    fig.update_yaxes(gridcolor=rgba("#94A3B8", .08), zeroline=False, linecolor=C["line"])
    return fig


def show(fig, where=None, height=420, title=None, legend=True):
    (where or st).plotly_chart(style_fig(fig, height, title, legend), width="stretch", config=PCFG)


def add_band(fig, x, lo, hi, color, name, alpha=.16):
    fig.add_scatter(x=x, y=hi, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=x, y=lo, fill="tonexty", fillcolor=rgba(color, alpha), line=dict(width=0), name=name, hoverinfo="skip")


RANGE_BTNS = dict(buttons=[dict(count=6, label="6M", step="month", stepmode="backward"),
                           dict(count=1, label="1Y", step="year", stepmode="backward"),
                           dict(count=2, label="2Y", step="year", stepmode="backward"),
                           dict(step="all", label="All")],
                  bgcolor=C["card2"], activecolor=rgba(C["sky"], .5), bordercolor=C["line"], borderwidth=1,
                  font=dict(color=C["text"]), x=0, y=1.08)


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
PAGES = {"🏠  Dashboard": "Dashboard", "📈  Forecasts": "Forecasts", "🏆  Model Performance": "Model Performance",
         "💡  Insights": "Insights", "🔬  Data Explorer": "Data Explorer"}
with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-logo">💧</div><div class="brand-name">EnvIprint</div></div>'
                '<div class="brand-sub">Data-centre water footprint</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-label">Navigate</div>', unsafe_allow_html=True)
    page = PAGES[st.radio("Navigation", list(PAGES), label_visibility="collapsed")]
    st.markdown('<div class="side-label">Region</div>', unsafe_allow_html=True)
    reg_pick = st.segmented_control("Region", ["🇮🇳 India", "🇺🇸 US"], default="🇮🇳 India",
                                    label_visibility="collapsed", key="region")
    region = (reg_pick or "🇮🇳 India").split(" ", 1)[1]
    st.markdown('<div class="side-label">Display</div>', unsafe_allow_html=True)
    smooth = st.slider("Smoothing window (days)", 7, 90, 30, 1, help="Rolling-average window used on trend charts")
    st.markdown('<div class="side-foot">📚 CSET369 Time Series Analysis · Phase 3<br>'
                'Models: Prophet · SARIMA · Holt-Winters · XGBoost · LSTM</div>', unsafe_allow_html=True)


def region_frames(reg):
    s = raw.set_index("date")[COLS[reg]].asfreq("D").interpolate()
    return (s, s.resample("MS").mean(), data["future_daily"].query("Region == @reg").set_index("date"),
            data["future_monthly"].query("Region == @reg").set_index("date"))


series, monthly, fd, fm = region_frames(region)
mreg = metrics.query("Region == @region")
best = mreg.query("Level == 'Monthly'").sort_values("MAE").iloc[0]
clean = lambda m: m.replace(" (daily→monthly)", "")

# ================================================================ DASHBOARD
if page == "Dashboard":
    hero("Overview", "Data Centre Water Footprint",
         f"How much water {region}'s data centres consume today, how fast it is growing, and where it is heading by 2030.",
         region)

    last365 = series.iloc[-365:].mean(); prev365 = series.iloc[-730:-365].mean()
    yoy = (last365 / prev365 - 1) * 100
    f2030 = fd.loc["2030", "Prophet"].mean()
    growth = (f2030 / last365 - 1) * 100
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "💧", "Avg daily use · 12 m", f"{last365:,.0f}", UNIT, accent=C["sky"], spark=monthly.iloc[-12:].values)
    kpi(c2, "📊", "Year-on-year", f"{yoy:+.1f}%", "vs previous 12 months", "up" if yoy > 0 else "down",
        accent=C["teal"], spark=series.rolling(365).mean().resample("MS").last().dropna().values)
    kpi(c3, "🔮", "Projected 2030 avg", f"{f2030:,.0f}", f"{growth:+.0f}% vs today (Prophet)", "warn",
        accent=C["violet"], spark=fm["Prophet"].resample("YS").mean().values)
    kpi(c4, "🏆", "Best model", clean(best["Model"]), f"MAPE {best['MAPE']:.2f}% · MAE {best['MAE']:.1f}", "up",
        accent=C["amber"], spark=-metrics.query("Region == @region & Level == 'Monthly'").sort_values("MAE", ascending=False)["MAE"].values)

    # ---- main chart + perspective panel
    section("Historical consumption & forecast to 2030", "drag to zoom · use the range buttons", C["sky"])
    left, right = st.columns([3, 1])
    with left:
        fig = go.Figure()
        fig.add_vrect(x0=fd.index[0], x1=fd.index[-1], fillcolor=rgba(C["violet"], .06), line_width=0)
        fig.add_annotation(x=fd.index[len(fd) // 2], y=1, yref="paper", text="FORECAST", showarrow=False,
                           font=dict(color=C["violet"], size=11), yanchor="bottom")
        fig.add_scatter(x=series.index, y=series, name="Daily", line=dict(color=rgba("#94A3B8", .35), width=1))
        fig.add_scatter(x=series.index, y=series.rolling(smooth, min_periods=smooth // 2).mean(),
                        name=f"{smooth}-day average", line=dict(color=C["sky"], width=3, shape="spline"))
        add_band(fig, fd.index, fd["Prophet_lower"], fd["Prophet_upper"], C["violet"], "80% interval", .14)
        fig.add_scatter(x=fd.index, y=fd["Prophet"].rolling(smooth, min_periods=1).mean(), name="Forecast (Prophet)",
                        line=dict(color=C["violet"], width=2.5, dash="dot"))
        fig.update_xaxes(rangeselector=RANGE_BTNS, rangeslider=dict(visible=True, thickness=.06, bgcolor=C["card2"]))
        fig.update_yaxes(title=UNIT)
        show(fig, height=470)
    with right:
        recent = series.iloc[-30:].mean()
        pools = recent / 2.5
        people = recent * 1e6 / 150 / 1e6
        fill = min(max(growth, 5), 95)
        st.markdown(
            f'<div class="card" style="height:100%"><div class="kpi-label" style="margin-bottom:12px">In perspective · last 30 days</div>'
            f'<div class="eq"><span class="eq-ico">🏊</span><div><div class="eq-val">{pools:,.0f}</div>'
            f'<div class="eq-lbl">Olympic pools every day</div></div></div>'
            f'<div class="eq"><span class="eq-ico">👥</span><div><div class="eq-val">{people:,.1f} M</div>'
            f'<div class="eq-lbl">people\'s daily water needs (150 L)</div></div></div>'
            f'<div class="kpi-label" style="margin:16px 0 6px; text-align:center">Growth to 2030</div>'
            f'<div class="liquid-wrap"><div class="liquid"><div class="liquid-fill" style="height:{fill:.0f}%"></div>'
            f'<div class="liquid-label"><div>{growth:+.0f}%<small>VS TODAY</small></div></div></div></div></div>',
            unsafe_allow_html=True)

    # ---- annual + polar seasonality
    a, b = st.columns([3, 2])
    combined = pd.concat([series, fd["Prophet"].loc[fd.index > series.index[-1]]])
    ann = (combined.resample("YS").sum() / 1000).loc["2024":"2030"]
    last_actual_year = series.index[-1].year
    kind = ["Actual" if y < last_actual_year else "Actual + forecast" if y == last_actual_year else "Forecast"
            for y in ann.index.year]
    colors = {"Actual": C["teal"], "Actual + forecast": C["sky"], "Forecast": C["violet"]}
    fig = go.Figure()
    for k in colors:
        m = [x == k for x in kind]
        if any(m):
            fig.add_bar(x=ann.index.year[m].astype(str), y=ann.values[m], name=k,
                        marker=dict(color=colors[k], line=dict(width=0), cornerradius=8,
                                    pattern_shape="/" if k == "Forecast" else "", pattern_fgcolor=rgba("#ffffff", .25)),
                        text=[f"{v:,.0f}" for v in ann.values[m]], textposition="outside",
                        hovertemplate="%{x}: %{y:,.0f} billion L<extra>" + k + "</extra>")
    fig.update_layout(hovermode="closest", bargap=.3)
    fig.update_yaxes(title="Billion litres", range=[0, ann.max() * 1.18])
    show(fig, a, 380, "Annual water use (billion litres)")

    seas = series.groupby(series.index.month).mean()
    months = pd.to_datetime(seas.index, format="%m").strftime("%b")
    fig = go.Figure(go.Barpolar(r=seas.values, theta=list(months), marker=dict(
        color=seas.values, colorscale=[[0, C["teal"]], [.5, C["sky"]], [1, C["coral"]]], line=dict(color=C["bg"], width=2)),
        hovertemplate="%{theta}: %{r:,.0f} ML/day<extra></extra>"))
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[seas.min() * .9, seas.max() * 1.02],
                      showticklabels=False, gridcolor=rgba("#94A3B8", .12)),
                      angularaxis=dict(direction="clockwise", rotation=90, gridcolor=rgba("#94A3B8", .12))),
                      hovermode="closest")
    show(fig, b, 380, f"Seasonality wheel · peak in {months[seas.argmax()]}", legend=False)

    # ---- heatmap + comparison
    section("Monthly intensity heatmap", "average ML/day by year × month", C["coral"])
    hm = series.groupby([series.index.year, series.index.month]).mean().unstack()
    fig = go.Figure(go.Heatmap(z=hm.values, x=pd.to_datetime(hm.columns, format="%m").strftime("%b"), y=hm.index.astype(str),
                               colorscale=[[0, "#0C4A6E"], [.5, C["sky"]], [1, C["coral"]]], xgap=4, ygap=4,
                               text=np.where(np.isnan(hm.values), "", np.vectorize(lambda v: f"{v:,.0f}")(np.nan_to_num(hm.values))),
                               texttemplate="%{text}", hovertemplate="%{x} %{y}: %{z:,.0f} ML/day<extra></extra>",
                               colorbar=dict(thickness=10, outlinewidth=0)))
    fig.update_layout(hovermode="closest")
    show(fig, height=280, legend=False)

    if st.toggle("🌏 Compare India vs US growth (indexed, first month = 100)", value=False):
        fig = go.Figure()
        for reg, col in [("India", C["amber"]), ("US", C["sky"])]:
            _, mo, _, fmo = region_frames(reg)
            base = mo.iloc[0]
            fig.add_scatter(x=mo.index, y=mo / base * 100, name=f"{FLAGS[reg]} {reg} actual", line=dict(color=col, width=3))
            fig.add_scatter(x=fmo.index, y=fmo["Prophet"] / base * 100, name=f"{FLAGS[reg]} {reg} forecast",
                            line=dict(color=col, width=2, dash="dot"))
        fig.update_yaxes(title="Index (first month = 100)")
        show(fig, height=380, title="Relative growth — which region is scaling faster?")

# ================================================================ FORECASTS
elif page == "Forecasts":
    hero("Forecasting lab", "Forecast Analysis",
         "Backtest every model against reality, explore future projections with confidence bands, "
         "simulate efficiency scenarios, or predict any single day.", region)

    tab1, tab2, tab3, tab4 = st.tabs(["🧪 Backtest", "🔮 Future forecast", "🎛️ Scenario simulator", "📅 Predict a date"])

    with tab1:
        td = data["test_daily"].query("Region == @region").set_index("date")
        tm = data["test_monthly"].query("Region == @region").set_index("date")
        c1, c2 = st.columns([3, 1])
        level = c2.segmented_control("Granularity", ["Monthly", "Daily"], default="Monthly", key="bt_level") or "Monthly"
        if level == "Daily":
            options = ["Prophet", "SARIMAX + Fourier", "XGBoost", "LSTM", "Seasonal-naive"]
            frame = td
        else:
            options = ["Prophet", "SARIMA", "Holt-Winters", "XGBoost", "LSTM", "Seasonal-naive"]
            frame = tm.rename(columns=clean)
        chosen = c1.pills("Models", options, selection_mode="multi",
                          default=["Prophet", "SARIMA" if level == "Monthly" else "SARIMAX + Fourier", "LSTM"],
                          key=f"bt_models_{level}")
        show_ci = level == "Daily" and "Prophet" in chosen and c2.toggle("Prophet band", True)

        chart, side = st.columns([3, 1])
        fig = go.Figure()
        if show_ci:
            add_band(fig, td.index, td["Prophet_lower"], td["Prophet_upper"], C["sky"], "Prophet 80% interval")
        mode = "lines+markers" if level == "Monthly" else "lines"
        fig.add_scatter(x=frame.index, y=frame["Actual"], name="Actual", mode=mode,
                        line=dict(color=COLORS["Actual"], width=3 if level == "Monthly" else 1.3),
                        marker=dict(size=8, line=dict(color=C["bg"], width=2)))
        for m in chosen:
            fig.add_scatter(x=frame.index, y=frame[m], name=m, mode=mode, marker=dict(size=6),
                            line=dict(color=COLORS[m], width=2.4, dash="solid" if m == "Prophet" else "dash"))
        fig.update_yaxes(title=UNIT)
        show(fig, chart, 460, f"{level} forecast vs actual · Nov 2025 – Oct 2026")

        acc = mreg.query("Level == @level & Model.str.startswith('Prophet')", engine="python").iloc[0]
        g = go.Figure(go.Indicator(mode="gauge+number", value=100 - acc["MAPE"], number=dict(suffix="%", font=dict(size=34)),
                                   title=dict(text="Prophet accuracy", font=dict(size=13, color=C["muted"])),
                                   gauge=dict(axis=dict(range=[80, 100], tickcolor=C["muted"]), bar=dict(color=C["sky"], thickness=.3),
                                              bgcolor=C["card2"], borderwidth=0,
                                              steps=[dict(range=[80, 90], color=rgba(C["coral"], .18)),
                                                     dict(range=[90, 95], color=rgba(C["amber"], .18)),
                                                     dict(range=[95, 100], color=rgba(C["green"], .18))])))
        g.update_layout(margin=dict(l=24, r=24, t=50, b=10))
        show(g, side, 240, legend=False)
        side.markdown(f'<div class="card"><div class="kpi-label">{level} MAE · RMSE</div>'
                      f'<div class="kpi-value" style="font-size:1.3rem">{acc["MAE"]:.1f} · {acc["RMSE"]:.1f}</div>'
                      f'<div class="kpi-sub muted">MAPE {acc["MAPE"]:.2f}% on the held-out year</div></div>',
                      unsafe_allow_html=True)

        if chosen:
            section("Error distribution", "actual − predicted · tighter boxes = more reliable", C["coral"])
            fig = go.Figure()
            for m in chosen:
                fig.add_box(y=frame["Actual"] - frame[m], name=m, marker_color=COLORS[m], boxmean=True,
                            line=dict(width=1.5), fillcolor=rgba(COLORS[m], .25))
            fig.add_hline(y=0, line_dash="dot", line_color=C["muted"])
            fig.update_layout(hovermode="closest")
            show(fig, height=300, legend=False)

    with tab2:
        c1, c2, c3 = st.columns([2, 1.2, 0.8])
        models = c1.pills("Models", ["Prophet", "SARIMA", "Holt-Winters"], selection_mode="multi",
                          default=["Prophet", "SARIMA"], key="fut_models")
        horizon = c2.select_slider("Horizon", ["3 months", "12 months", "To 2028", "To 2030"], value="12 months")
        ci = c3.toggle("Intervals", True)
        end = {"3 months": fm.index[2], "12 months": fm.index[11],
               "To 2028": pd.Timestamp("2028-12-01"), "To 2030": pd.Timestamp("2030-12-01")}[horizon]
        f = fm.loc[:end]
        hist = monthly.iloc[-24:]
        fig = go.Figure()
        fig.add_scatter(x=hist.index, y=hist, name="Actual (monthly avg)", mode="lines+markers",
                        line=dict(color=COLORS["Actual"], width=3, shape="spline"), marker=dict(size=7))
        for m in models:
            if ci and m in ["Prophet", "SARIMA"]:
                add_band(fig, f.index, f[f"{m}_lower"], f[f"{m}_upper"], COLORS[m], f"{m} interval", .14)
            fig.add_scatter(x=[hist.index[-1], *f.index], y=[hist.iloc[-1], *f[m]], name=m, mode="lines",
                            line=dict(color=COLORS[m], width=2.6, dash="dash", shape="spline"))
        fig.add_shape(type="line", x0=monthly.index[-1], x1=monthly.index[-1], y0=0, y1=1, yref="paper",
                      line=dict(dash="dot", color=C["muted"]))
        fig.add_annotation(x=monthly.index[-1], y=1, yref="paper", text="today ▸", showarrow=False,
                           font=dict(color=C["muted"]), xanchor="left", yanchor="bottom")
        fig.update_yaxes(title=UNIT)
        show(fig, height=470, title=f"Monthly forecast · {horizon}")

        if models:
            k = st.columns(len(models))
            for col, m in zip(k, models):
                kpi(col, "📍", f"{m} · {f.index[-1]:%b %Y}", f"{f[m].iloc[-1]:,.0f}",
                    f"{(f[m].iloc[-1] / hist.iloc[-1] - 1) * 100:+.1f}% vs latest month", "warn",
                    accent=COLORS[m], spark=f[m].values)
            with st.expander("📋 Forecast table"):
                tbl = f[models].copy(); tbl.index = tbl.index.strftime("%b %Y")
                st.dataframe(tbl.round(1), width="stretch", height=260)
        st.download_button("⬇ Export forecast (CSV)", f.to_csv().encode(), f"{region.lower()}_forecast.csv", "text/csv")

    with tab3:
        st.markdown('<div class="card">🎛️ <b>What if?</b> Adjust the levers below to see how efficiency gains or extra demand '
                    'would bend the Prophet projection. Efficiency ramps in linearly and reaches its full effect by Dec 2030.</div>',
                    unsafe_allow_html=True)
        st.write("")
        s1, s2, s3 = st.columns(3)
        eff = s1.slider("💨 Cooling & grid water-efficiency gain (%)", 0, 50, 15)
        extra = s2.slider("🚀 Extra demand growth (% per year)", -5.0, 15.0, 0.0, 0.5,
                          help="e.g. AI workload boom on top of the trend the model already learned")
        start = s3.selectbox("Policy starts", [2027, 2028, 2029], index=0)
        base = fm["Prophet"]
        yrs = np.clip((base.index - pd.Timestamp(f"{start}-01-01")).days / 365.25, 0, None)
        ramp = np.clip(yrs / max((pd.Timestamp("2030-12-01") - pd.Timestamp(f"{start}-01-01")).days / 365.25, 1e-9), 0, 1)
        scen = base * (1 + extra / 100) ** yrs * (1 - eff / 100 * ramp)
        days = base.index.days_in_month
        saved = ((base - scen) * days).sum() / 1000

        fig = go.Figure()
        fig.add_scatter(x=monthly.index[-24:], y=monthly.iloc[-24:], name="Actual", line=dict(color=COLORS["Actual"], width=3))
        fig.add_scatter(x=base.index, y=base, name="Baseline (Prophet)", line=dict(color=C["violet"], width=2.5, dash="dot"))
        fig.add_scatter(x=scen.index, y=scen, name="Scenario", fill="tonexty",
                        fillcolor=rgba(C["green"] if saved >= 0 else C["coral"], .18),
                        line=dict(color=C["green"] if saved >= 0 else C["coral"], width=3.5, shape="spline"))
        fig.update_yaxes(title=UNIT)
        show(fig, height=430, title="Baseline vs scenario")
        k1, k2, k3 = st.columns(3)
        kpi(k1, "💧", "Water saved to 2030" if saved >= 0 else "Extra water to 2030", f"{abs(saved):,.0f}", "billion litres",
            "up" if saved >= 0 else "down", accent=C["green"] if saved >= 0 else C["coral"])
        kpi(k2, "🏊", "Olympic pools", f"{abs(saved) * 1000 / 2.5:,.0f}", "equivalent volume", "muted", accent=C["sky"])
        kpi(k3, "🎯", "Dec 2030 daily use", f"{scen.iloc[-1]:,.0f}", f"{(scen.iloc[-1] / base.iloc[-1] - 1) * 100:+.1f}% vs baseline",
            "up" if scen.iloc[-1] <= base.iloc[-1] else "down", accent=C["violet"])

    with tab4:
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown('<div class="card">📅 Pick any future date to get the predicted daily water consumption '
                        '(Prophet — best model).</div>', unsafe_allow_html=True)
            st.write("")
            day = st.date_input("Date", value=fd.index[30].date(), min_value=fd.index[0].date(), max_value=fd.index[-1].date())
        row = fd.loc[pd.Timestamp(day)]
        same_last_year = series.get(pd.Timestamp(day) - pd.DateOffset(years=1))
        with c2:
            k1, k2, k3 = st.columns(3)
            kpi(k1, "🔮", "Predicted", f"{row['Prophet']:,.1f}", UNIT, accent=C["sky"])
            kpi(k2, "↔️", "80% interval", f"{row['Prophet_lower']:,.0f}–{row['Prophet_upper']:,.0f}", UNIT, accent=C["violet"])
            if same_last_year is not None and not np.isnan(same_last_year):
                ch = (row["Prophet"] / same_last_year - 1) * 100
                kpi(k3, "🔁", "Vs same day last year", f"{ch:+.1f}%", f"actual then: {same_last_year:,.0f}",
                    "up" if ch > 0 else "down", accent=C["teal"])
            else:
                kpi(k3, "🗓️", "Day of week", pd.Timestamp(day).strftime("%A"), pd.Timestamp(day).strftime("%d %b %Y"), accent=C["teal"])
        win = fd.loc[pd.Timestamp(day) - pd.Timedelta(days=45): pd.Timestamp(day) + pd.Timedelta(days=45)]
        fig = go.Figure()
        add_band(fig, win.index, win["Prophet_lower"], win["Prophet_upper"], C["sky"], "80% interval", .18)
        fig.add_scatter(x=win.index, y=win["Prophet"], name="Prophet", line=dict(color=C["sky"], width=2.5))
        fig.add_scatter(x=[pd.Timestamp(day)], y=[row["Prophet"]], mode="markers", name="Selected date",
                        marker=dict(size=18, color=C["amber"], symbol="star", line=dict(color="white", width=1.5)))
        show(fig, height=380, title="±45 days around the selected date")

# ================================================================ MODEL PERFORMANCE
elif page == "Model Performance":
    hero("Leaderboard", "Model Performance",
         "Classical (Phase 2) vs advanced (Phase 3) models evaluated on the same held-out year.", region)
    c1, c2 = st.columns(2)
    level = c1.segmented_control("Evaluation level", ["Monthly", "Daily"], default="Monthly", key="mp_level") or "Monthly"
    metric = c2.segmented_control("Rank by", ["MAE", "RMSE", "MAPE"], default="MAE", key="mp_metric") or "MAE"

    t = mreg.query("Level == @level").copy()
    t["Model"] = t["Model"].map(clean)
    t = t.sort_values(metric).reset_index(drop=True)
    unit = "%" if metric == "MAPE" else ""
    st.write("")
    p2, p1, p3 = st.columns([1, 1.15, 1])
    podium = [(p1, 0, "🥇", "#FBBF24", rgba("#FBBF24", .18)), (p2, 1, "🥈", "#CBD5E1", rgba("#CBD5E1", .12)),
              (p3, 2, "🥉", "#F59E0B", rgba("#B45309", .16))]
    for col, i, medal, pc, pb in podium:
        if i < len(t):
            r = t.iloc[i]
            pad = "28px" if i == 0 else "16px"
            col.markdown(f'<div class="podium" style="--pc:{pc}; --pb:{pb}; padding-top:{pad}; animation-delay:{i * .1}s">'
                         f'<div class="medal">{medal}</div><div class="name">{r["Model"]}</div>'
                         f'<div class="type">{r["Type"]}</div><div class="score">{r[metric]:.2f}{unit}</div>'
                         f'<div class="kpi-sub muted">{metric}</div></div>', unsafe_allow_html=True)

    base = t.query("Model == 'Seasonal-naive'")[metric].iloc[0]
    st.write("")
    st.markdown(f'<div style="text-align:center"><span class="badge">🚀 {t.iloc[0]["Model"]} beats the seasonal-naive '
                f'baseline by {(1 - t.iloc[0][metric] / base) * 100:.0f}% on {metric}</span></div>', unsafe_allow_html=True)

    a, b = st.columns([3, 2])
    tt = t.sort_values(metric, ascending=False)
    fig = go.Figure(go.Bar(y=tt["Model"], x=tt[metric], orientation="h",
                           marker=dict(color=[C["sky"] if x == "Advanced" else C["amber"] for x in tt["Type"]], cornerradius=6),
                           text=[f"{v:.2f}{unit}" for v in tt[metric]], textposition="outside",
                           hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(range=[0, tt[metric].max() * 1.2])
    show(fig, a, 400, f"{metric} by model · 🔵 advanced  🟠 classical", legend=False)

    sel = b.multiselect("Radar models", list(t["Model"]), default=list(t["Model"][:3]), key="radar")
    fig = go.Figure()
    cats = ["MAE", "RMSE", "MAPE"]
    for m in sel:
        r = t.set_index("Model").loc[m]
        score = [t[c].min() / r[c] * 100 for c in cats]
        fig.add_scatterpolar(r=score + score[:1], theta=cats + cats[:1], name=m, fill="toself",
                             line=dict(color=COLORS.get(m, C["sky"]), width=2), fillcolor=rgba(COLORS.get(m, C["sky"]), .15))
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 100], gridcolor=rgba("#94A3B8", .15),
                      tickfont=dict(size=9)), angularaxis=dict(gridcolor=rgba("#94A3B8", .15))), hovermode="closest")
    show(fig, b, 340, "Relative score (best = 100)")

    section("Full results", "", C["teal"])
    st.dataframe(t[["Model", "Type", "MAE", "RMSE", "MAPE"]], width="stretch", hide_index=True,
                 column_config={"MAE": st.column_config.NumberColumn(format="%.2f"),
                                "RMSE": st.column_config.NumberColumn(format="%.2f"),
                                "MAPE": st.column_config.ProgressColumn("MAPE (%)", format="%.2f%%", min_value=0,
                                                                        max_value=float(t["MAPE"].max()))})

    with st.expander("🧠 Why does performance differ?"):
        st.markdown("""
- **Prophet** matches the data's structure (trend + yearly + weekly seasonality) and chose *multiplicative* seasonality, so it captures seasonal swings that grow with the level.
- **SARIMA** is the best classical model but learns from only 37 monthly points (~2 cycles).
- **XGBoost** needs detrending (trees can't extrapolate); a straight-line trend fits India well but not the curved US growth.
- **LSTM** has too little data for a neural network, and its 358-day recursive forecast accumulates errors.
""")

# ================================================================ INSIGHTS
elif page == "Insights":
    hero("Insights", "What the Data Says",
         "Where the water actually goes, how much is wasted above efficiency benchmarks, and which days surprised the model.",
         region)
    r = raw.assign(year=raw["date"].dt.year, month=raw["date"].dt.month)

    section("Direct (cooling) vs indirect (power generation) water — US", "", C["sky"])
    sh = r.groupby("year")[["us_direct_water_million_l", "us_indirect_water_million_l"]].sum()
    pct = sh.div(sh.sum(axis=1), axis=0) * 100
    a, b, c = st.columns([2, 1.3, 1.2])
    fig = go.Figure()
    fig.add_bar(x=pct.index.astype(str), y=pct["us_direct_water_million_l"], name="Direct (on-site cooling)",
                marker=dict(color=C["sky"], cornerradius=4))
    fig.add_bar(x=pct.index.astype(str), y=pct["us_indirect_water_million_l"], name="Indirect (power plants)",
                marker=dict(color="#334155"))
    fig.update_layout(barmode="stack", hovermode="x unified")
    fig.update_yaxes(title="% of total")
    show(fig, a, 340)
    yr = b.pills("Year", [str(y) for y in sh.index], default=str(sh.index[-1]), key="donut_year") or str(sh.index[-1])
    v = sh.loc[int(yr)]
    fig = go.Figure(go.Pie(labels=["Direct", "Indirect"], values=v.values, hole=.65, sort=False,
                           marker=dict(colors=[C["sky"], "#334155"], line=dict(color=C["bg"], width=3)),
                           textinfo="percent", hovertemplate="%{label}: %{value:,.0f} ML<extra></extra>"))
    fig.update_layout(annotations=[dict(text=f"<b>{v.sum() / 1e6:,.2f}</b><br>trillion L", showarrow=False,
                                        font=dict(size=14, color=C["text"]))], hovermode="closest")
    show(fig, b, 280, legend=False)
    c.markdown(f'<div class="card" style="height:100%"><div class="kpi-label">Indirect share</div>'
               f'<div class="kpi-value">{pct["us_indirect_water_million_l"].min():.0f}–{pct["us_indirect_water_million_l"].max():.0f}%</div>'
               f'<div class="kpi-sub muted" style="line-height:1.55; margin-top:8px">Most water is used by power plants, not on site. '
               f'Cleaner, less water-intensive electricity matters more than cooling efficiency alone.<br><br>'
               f'Direct share: <b class="warn">{pct["us_direct_water_million_l"].iloc[0]:.1f}% → '
               f'{pct["us_direct_water_million_l"].iloc[-1]:.1f}%</b></div></div>', unsafe_allow_html=True)

    section("Excess cooling water above the efficiency benchmark — US", "", C["coral"])
    ex_y = r.groupby("year")["us_excess_direct_water_pct"].mean()
    ex_m = r.groupby("month")[["us_excess_direct_water_pct", "us_fleet_tmax_c_synthetic"]].mean()
    a, b = st.columns(2)
    fig = go.Figure(go.Bar(x=ex_y.index.astype(str), y=ex_y.values,
                           marker=dict(color=ex_y.values, colorscale=[[0, C["amber"]], [1, C["coral"]]], cornerradius=8),
                           text=[f"{v:.0f}%" for v in ex_y.values], textposition="outside"))
    fig.update_yaxes(range=[0, ex_y.max() * 1.25])
    show(fig, a, 340, "Average excess above benchmark by year (%)", legend=False)
    mlab = pd.to_datetime(ex_m.index, format="%m").strftime("%b")
    fig = go.Figure()
    fig.add_bar(x=mlab, y=ex_m["us_excess_direct_water_pct"], name="Excess %",
                marker=dict(color=rgba(C["coral"], .7), cornerradius=4))
    fig.add_scatter(x=mlab, y=ex_m["us_fleet_tmax_c_synthetic"], name="Max temp (°C)", yaxis="y2",
                    line=dict(color=C["amber"], width=3, shape="spline"), mode="lines+markers")
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="°C", showgrid=False))
    show(fig, b, 340, "Excess % vs temperature by month")

    corr = raw["us_fleet_tmax_c_synthetic"].corr(raw["us_excess_direct_water_pct"])
    with st.expander(f"🌡️ Explore: temperature vs excess (daily, r = {corr:.2f})", expanded=False):
        fig = go.Figure(go.Scatter(x=raw["us_fleet_tmax_c_synthetic"], y=raw["us_excess_direct_water_pct"], mode="markers",
                                   marker=dict(size=6, color=raw["date"].dt.year, colorscale="Plasma", opacity=.7,
                                               colorbar=dict(title="Year", thickness=10, outlinewidth=0)),
                                   text=raw["date"].dt.strftime("%d %b %Y"),
                                   hovertemplate="%{text}<br>%{x:.1f} °C → %{y:.1f}% excess<extra></extra>"))
        k, c0 = np.polyfit(raw["us_fleet_tmax_c_synthetic"], raw["us_excess_direct_water_pct"], 1)
        xs = np.linspace(raw["us_fleet_tmax_c_synthetic"].min(), raw["us_fleet_tmax_c_synthetic"].max(), 50)
        fig.add_scatter(x=xs, y=k * xs + c0, mode="lines", line=dict(color="white", dash="dash"), name="trend")
        fig.update_layout(hovermode="closest")
        fig.update_xaxes(title="Fleet max temperature (°C)"); fig.update_yaxes(title="Excess %")
        show(fig, height=380, legend=False)
    st.info(f"Excess grew from **{ex_y.iloc[0]:.0f}%** ({ex_y.index[0]}) to **{ex_y.iloc[-1]:.0f}%** ({ex_y.index[-1]}) and peaks in summer. "
            f"Daily correlation with temperature is only **r = {corr:.2f}**, so growth in load, not just heat, drives the excess.")

    td = data["test_daily"].query("Region == @region").set_index("date")
    err = td["Actual"] - td["Prophet"]
    sig = st.slider("Anomaly sensitivity (σ threshold)", 1.5, 4.0, 3.0, 0.25,
                    help="Lower = flag more days as anomalous")
    anom = err[np.abs(err - err.mean()) > sig * err.std()]
    section(f"Anomalies — test days the best model could not explain ({len(anom)})", f"{FLAGS[region]} {region}", C["amber"])
    fig = go.Figure()
    fig.add_scatter(x=td.index, y=td["Actual"], name="Actual", line=dict(color=COLORS["Actual"], width=1.2))
    fig.add_scatter(x=td.index, y=td["Prophet"], name="Prophet", line=dict(color=C["sky"], width=1.8, dash="dash"))
    fig.add_scatter(x=anom.index, y=td.loc[anom.index, "Actual"], mode="markers", name=f"Anomaly ({len(anom)})",
                    marker=dict(color=C["coral"], size=13, symbol="circle-open", line=dict(width=3)))
    show(fig, height=380)
    if len(anom):
        with st.expander("📋 Anomaly list"):
            st.dataframe(pd.DataFrame({"Actual": td.loc[anom.index, "Actual"], "Predicted": td.loc[anom.index, "Prophet"],
                                       "Error": anom}).round(1).rename_axis("Date"), width="stretch")

# ================================================================ DATA EXPLORER
elif page == "Data Explorer":
    hero("Explore", "Data Explorer", "Raw dataset, decomposition, distributions and stationarity tests.", region)
    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "🧾", "Observations", f"{len(raw):,}", "daily rows", accent=C["sky"])
    kpi(k2, "🗓️", "Period", f"{raw['date'].min():%b %y} – {raw['date'].max():%b %y}", "", accent=C["teal"])
    kpi(k3, "🧬", "Variables", f"{raw.shape[1]}", "columns", accent=C["violet"])
    miss = int(raw.isna().sum().sum())
    kpi(k4, "✅" if miss == 0 else "⚠️", "Missing values", f"{miss}", "clean dataset" if miss == 0 else "", "up" if miss == 0 else "warn",
        accent=C["green"])
    st.write("")

    tab1, tab2, tab3, tab4 = st.tabs(["🧩 Decomposition", "📊 Distribution", "🧪 Stationarity (ADF)", "🗃️ Raw data"])
    with tab1:
        dec = seasonal_decompose(monthly, model="additive", period=12)
        parts = [(dec.observed, "Observed", C["sky"]), (dec.trend, "Trend", C["violet"]),
                 (dec.seasonal, "Seasonal", C["teal"]), (dec.resid, "Residual", C["coral"])]
        fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=.05, subplot_titles=[p[1] for p in parts])
        for i, (comp, name, col) in enumerate(parts, 1):
            if name == "Residual":
                fig.add_bar(x=comp.index, y=comp, name=name, marker_color=col, row=i, col=1)
            else:
                fig.add_scatter(x=comp.index, y=comp, name=name, line=dict(color=col, width=2.5, shape="spline"),
                                fill="tozeroy" if name == "Seasonal" else None, fillcolor=rgba(col, .15), row=i, col=1)
        fig.update_annotations(font=dict(size=12, color=C["muted"]), x=0.01, xanchor="left")
        show(fig, height=680, title=f"Additive decomposition · monthly", legend=False)
    with tab2:
        yrs = series.index.year
        a, b = st.columns(2)
        fig = go.Figure(go.Histogram(x=series, nbinsx=50, marker=dict(color=C["sky"], line=dict(color=C["bg"], width=1))))
        fig.update_layout(hovermode="closest"); fig.update_xaxes(title=UNIT)
        show(fig, a, 360, "Distribution of daily values", legend=False)
        fig = go.Figure()
        pal = [C["teal"], C["sky"], C["violet"], C["coral"]]
        for i, y in enumerate(sorted(set(yrs))):
            fig.add_violin(y=series[yrs == y], name=str(y), line_color=pal[i % 4], fillcolor=rgba(pal[i % 4], .25),
                           box_visible=True, meanline_visible=True)
        fig.update_layout(hovermode="closest")
        show(fig, b, 360, "Spread by year", legend=False)
        dow = series.groupby(series.index.dayofweek).mean()
        fig = go.Figure(go.Bar(x=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], y=dow.values,
                               marker=dict(color=dow.values, colorscale=[[0, C["teal"]], [1, C["violet"]]], cornerradius=8)))
        fig.update_yaxes(range=[dow.min() * .97, dow.max() * 1.01])
        show(fig, height=300, title="Weekly pattern · average by day of week", legend=False)
    with tab3:
        rows = []
        for name, s in [("Daily level", series), ("Daily 1st difference", series.diff()),
                        ("Monthly level", monthly), ("Monthly 1st difference", monthly.diff())]:
            stat, p, *_ = adfuller(s.dropna(), autolag="AIC")
            rows.append({"Series": name, "ADF statistic": round(stat, 3), "p-value": round(p, 4),
                         "Result": "✅ Stationary" if p < 0.05 else "❌ Non-stationary"})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("H0: the series has a unit root. p < 0.05 → stationary. Level is non-stationary, first difference is stationary → d = 1.")
    with tab4:
        lo, hi = raw["date"].min().date(), raw["date"].max().date()
        rng = st.slider("Date range", lo, hi, (lo, hi), format="DD MMM YYYY")
        cols = st.multiselect("Columns", list(raw.columns), default=["date", "us_total_water_million_l",
                                                                     "india_dc_total_water_million_l", "us_fleet_tmax_c_synthetic"])
        view = raw[(raw["date"].dt.date >= rng[0]) & (raw["date"].dt.date <= rng[1])][cols]
        st.caption(f"{len(view):,} rows selected")
        st.dataframe(view, width="stretch", height=420, hide_index=True)
        st.download_button("⬇ Download selection (CSV)", view.to_csv(index=False).encode(), "dataset_selection.csv", "text/csv")

st.markdown('<div class="foot">💧 EnvIprint · Forecasting the water footprint of data centres · '
            'Built with Streamlit & Plotly</div>', unsafe_allow_html=True)
