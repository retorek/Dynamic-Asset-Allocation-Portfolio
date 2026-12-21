"""Portfolio Risk Simulator: build a portfolio, see the risk forecast for it, run it through the test period.

    streamlit run src/pipeline/interface/app.py

Layout and controls only; every computation is in engine.py. Reads data/app/ (see precompute.py) and tracked
result files; trains nothing and runs no network.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # `streamlit run` works without installing the package
from pipeline.config import PROJECT_ROOT, TRADING_DAYS_PER_YEAR as YEAR, load_config
from pipeline.interface import engine

APP = PROJECT_ROOT / "data" / "app"
NAVY, SLATE, RED, GREY, GREEN = "#0B2545", "#3E5C76", "#B23A3A", "#8C8C8C", "#2E7D4F"
NAMES = {"model": "Transformer model (EWMA-corrected)", "dcc_garch": "DCC-GARCH", "ewma": "EWMA",
         "ledoit_wolf": "Ledoit–Wolf", "historical": "Historical", "equal_weight": "Equal weight"}
COLORS = {"model": NAVY, "dcc_garch": SLATE, "ewma": "#B08D3C", "ledoit_wolf": "#6B8F71",
          "historical": GREY, "equal_weight": "#BDBDBD"}
FONT = "'Source Sans 3', 'Source Sans Pro', 'Source Sans', sans-serif"
CSS = """<style>
#MainMenu, footer, .stAppDeployButton, [data-testid="stDecoration"], [data-testid="stMainMenu"] {display: none}
h1 {font-family: 'Source Serif 4', 'Source Serif Pro', 'Source Serif', Georgia, serif; font-weight: 600; color: #0B2545}
.block-container {padding-top: 3.5rem}
.strip {display: flex; justify-content: space-between; border-bottom: 2px solid #0B2545; padding-bottom: 4px; color: #0B2545}
.strip b {font-size: 1.15rem}
.figs {display: flex; flex-wrap: wrap; border-top: 1px solid #D9D9D4; border-bottom: 1px solid #D9D9D4}
.figs div {padding: 8px 18px 8px 0}
.figs span {display: block; font-size: .8rem; color: #5F6670}
.figs b {font-size: 1.35rem; font-variant-numeric: tabular-nums}
table.rt {border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: .9rem}
table.rt th, table.rt td {border: 0; border-bottom: 1px solid #D9D9D4; padding: 3px 10px; text-align: right}
table.rt th {border-bottom: 1px solid #1B1F24; font-weight: 600}
table.rt th:first-child, table.rt td:first-child, table.words th:nth-child(2), table.words td:nth-child(2) {text-align: left}
</style>"""

MODELS = ["model", "dcc_garch", "ewma", "ledoit_wolf", "historical"]
SHORT = {"model": "Transformer", "dcc_garch": "DCC-GARCH", "ewma": "EWMA", "ledoit_wolf": "Ledoit–Wolf",
         "historical": "Historical"}
STRATEGY_NAMES = {"custom": "Custom", "min_variance": "Minimum variance", "risk_target": "Risk target",
                  "equal_weight": "Equal weight"}

pio.templates["desk"] = go.layout.Template(layout=dict(
    font=dict(family=FONT, color="#1B1F24", size=13), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
    colorway=[NAVY, SLATE], separators=".,", margin=dict(l=10, r=10, t=44, b=10),
    legend=dict(orientation="h", x=0, y=1, yref="container", yanchor="top", title_text=""),
    xaxis=dict(showgrid=False, zeroline=False, linecolor="#D9D9D4", automargin=True),
    yaxis=dict(gridcolor="#E6E6E1", zeroline=False, automargin=True)))


# ---------- data ----------

@st.cache_resource     # read-only arrays: cache_data would copy 38 MB on every lookup
def load_app() -> dict:
    """Pre-computed files; dates the user may choose are the test days only."""
    with np.load(APP / "tables.npz") as z:
        tables = {k: z[k] for k in z.files}
    with np.load(APP / "returns.npz") as z:
        dates, R, rf = pd.DatetimeIndex(z["dates"]), z["returns_pct"], z["rf_pct"]
    days = pd.read_csv(APP / "days.csv")
    return {"tables": tables, "dates": dates, "R": R, "rf": rf,
            "table_of_row": dict(zip(days["row"], range(len(days)))),
            "test_rows": days.loc[days["split"] == "test", "row"].to_numpy(),
            "meta": json.loads((APP / "meta.json").read_text(encoding="utf-8"))}


@st.cache_data
def load_csv(path: str, **kwargs) -> pd.DataFrame:
    """A tracked result file, by its path in the repo."""
    return pd.read_csv(PROJECT_ROOT / path, **kwargs)


def sigma_at(model: str, row: int) -> np.ndarray:
    """The forecast made at the close of one day, in float64."""
    data = load_app()
    return data["tables"][model][data["table_of_row"][row]].astype(np.float64)


def test_row(date) -> int:
    """Latest test day on or before a date; earlier days can never be chosen."""
    data = load_app()
    rows = data["test_rows"]
    k = data["dates"][rows].searchsorted(pd.Timestamp(date), side="right") - 1
    return int(rows[max(k, 0)])


def test_span() -> tuple:
    """First and last selectable date."""
    data = load_app()
    return tuple(data["dates"][data["test_rows"][k]].date() for k in (0, -1))


def day(row: int) -> str:
    """Date of a returns row as shown everywhere."""
    return f"{load_app()['dates'][row]:%d %b %Y}"


def cap_rule(capped: bool) -> tuple | None:
    """(max per fund, bond positions, max in bonds) from the config, or no cap."""
    cfg = load_config()
    pf = cfg["portfolio"]
    group = [cfg["tickers"].index(t) for t in pf["bond_group"]]
    return (pf["max_weight"], group, pf["bond_group_max"]) if capped else None


def settings() -> dict:
    """The sidebar's portfolio, as one value the pages and the simulation share."""
    s = st.session_state
    return {"model": s["model"], "strategy": s["strategy"], "custom": s["custom"] / 100,
            "cap": cap_rule(s["capped"]), "target_vol": s["target"]}


def target_weights(p: dict, row: int) -> np.ndarray:
    """The portfolio's weights from the forecast of that day."""
    return engine.strategy_weights(p["strategy"], sigma_at(p["model"], row), p["custom"], p["cap"], p["target_vol"])


def run_portfolio(p: dict, start: int, end: int, capital: float, rebalance: bool) -> dict:
    """Simulate one portfolio between two days."""
    data, cfg = load_app(), load_config()
    return engine.simulate(data["R"], data["rf"], lambda t: sigma_at(p["model"], t), lambda t: target_weights(p, t),
                           start, end, cfg["horizon"], capital, rebalance, cfg["simulator"]["var_level"],
                           cfg["trading_cost"])


def require_valid_weights() -> None:
    """Custom weights must be a full portfolio before any risk figure means something."""
    s = st.session_state
    if s["strategy"] == "custom" and abs(s["custom"].sum() - 100) > 0.01:
        st.markdown(f"**The custom weights add up to {s['custom'].sum():.2f}%. Press “Normalise to 100%” in the sidebar.**")
        st.stop()


# ---------- page pieces ----------

def table(df: pd.DataFrame, css: str = "rt") -> None:
    """A ruled table with right-aligned tabular figures."""
    st.html(df.to_html(index=False, classes=css, border=0))


def figures(items: list) -> None:
    """A ruled row of key figures."""
    st.html('<div class="figs">' + "".join(f"<div><span>{k}</span><b>{v}</b></div>" for k, v in items) + "</div>")


def chart(fig: go.Figure, height: int, note: str = "") -> None:
    """One chart style everywhere, with a research-note source line."""
    fig.update_layout(template="desk", height=height)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
    data = load_app()
    test = data["dates"][data["test_rows"]]
    st.caption(f"Source: Yahoo Finance; model forecasts. Test period {test[0].year}–{test[-1].year}. {note}")


def sorted_bars(labels: list, values: np.ndarray, color, axis: str) -> go.Figure:
    """Horizontal bars, largest on top."""
    order = np.argsort(values)
    fig = go.Figure(go.Bar(x=values[order], y=np.array(labels)[order], orientation="h",
                           marker_color=color if isinstance(color, str) else list(np.array(color)[order]),
                           text=[f"{v:.1f}" if abs(v) >= 0.05 else "" for v in values[order]],
                           textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    fig.update_layout(xaxis_title=axis)
    if values.min() < 0:          # keep the label of a negative bar clear of the fund names
        room = 0.15 * np.ptp(values)
        fig.update_xaxes(range=[values.min() - room, max(values.max(), 0) + room])
    fig.update_yaxes(showgrid=False)
    return fig


def percent(values: np.ndarray) -> list:
    """Two-decimal strings for a table column."""
    return [f"{v:.2f}" for v in values]


# ---------- sidebar ----------

def set_custom(weights_pct: np.ndarray) -> None:
    """Replace the custom portfolio and rebuild the editor around it."""
    s = st.session_state
    s["custom"] = weights_pct
    s["version"] += 1


def apply_edits() -> None:
    """Keep typed weights when the editor is hidden or rebuilt."""
    s = st.session_state
    weights = s["custom"].copy()
    for row, change in s[f"editor{s['version']}"]["edited_rows"].items():
        if "Weight (%)" in change:
            weights[int(row)] = max(change["Weight (%)"] or 0.0, 0.0)
    set_custom(weights)


def normalise() -> None:
    """Scale the typed weights to a fully invested portfolio."""
    total = st.session_state["custom"].sum()
    if total > 0:
        set_custom(st.session_state["custom"] * 100 / total)


def adopt(w: np.ndarray) -> None:
    """Take the suggested portfolio over as the user's own."""
    st.session_state["strategy"] = "custom"
    set_custom(100 * w / w.sum())


def set_asof(date) -> None:
    """Move the as-of date from a button."""
    st.session_state["asof"] = date


def init_state() -> None:
    """Defaults, and keep the values of controls that are not on screen."""
    cfg, s = load_config(), st.session_state
    first, last = test_span()
    n = len(cfg["tickers"])
    defaults = {"capital": float(cfg["simulator"]["capital"]), "asof": last, "model": "model",
                "strategy": "min_variance", "capped": False, "target": float(cfg["portfolio"]["risk_target_default"]),
                "rebalance": True, "sim_start": first, "sim_end": last,
                "benchmarks": ["Equal weight", benchmark_name("dcc_garch")]}
    for key, value in defaults.items():
        s[key] = s.get(key, value)   # re-assigning stops Streamlit dropping values of controls not drawn last run
    s.setdefault("custom", np.full(n, 100 / n))
    s.setdefault("version", 0)


def sidebar() -> None:
    """The portfolio, shared by all pages."""
    cfg, s = load_config(), st.session_state
    first, last = test_span()
    with st.sidebar:
        st.number_input("Capital (USD)", min_value=1.0, step=10000.0, format="%.0f", key="capital")
        st.date_input("As-of date", min_value=first, max_value=last, key="asof", format="DD/MM/YYYY")
        st.caption(f"Forecast of {day(test_row(s['asof']))}. Test-period days only.")
        st.selectbox("Risk model", MODELS, format_func=NAMES.get, key="model")
        st.radio("Allocation strategy", engine.STRATEGIES, format_func=STRATEGY_NAMES.get, key="strategy")
        if s["strategy"] in ("min_variance", "risk_target"):
            pf = cfg["portfolio"]
            caps = {False: "No cap", True: f"{pf['max_weight']:.0%} per fund, {pf['bond_group_max']:.0%} bonds"}
            st.radio("Cap", [False, True], format_func=caps.get, key="capped")
        if s["strategy"] == "risk_target":
            low, high = cfg["portfolio"]["risk_target_range"]
            st.slider("Target annualised volatility (%)", float(low), float(high), step=0.5, key="target")
            st.caption("An illustration of risk targeting, not investment advice.")
        if s["strategy"] == "custom":
            st.data_editor(pd.DataFrame({"Fund": cfg["tickers"], "Weight (%)": s["custom"]}), hide_index=True,
                           height=320, disabled=["Fund"], key=f"editor{s['version']}", on_change=apply_edits,
                           column_config={"Weight (%)": st.column_config.NumberColumn(format="%.2f")})
            st.caption(f"Total {s['custom'].sum():.2f}%")
            st.button("Normalise to 100%", on_click=normalise)
        st.radio("Rebalancing", [True, False], key="rebalance",
                 format_func=lambda v: f"Every {cfg['horizon']} trading days" if v else "Buy and hold")


# ---------- page 1 ----------

def holdings_table(w: np.ndarray, sigma: np.ndarray, capital: float) -> None:
    """What is held, what it is worth and how volatile each fund is expected to be."""
    data = load_app()
    funds = data["meta"]["funds"]
    order = np.argsort(-w)
    vol = np.sqrt(np.diag(sigma) * YEAR)
    out = pd.DataFrame({"Fund": [funds[i]["ticker"] for i in order],
                        "Asset class": [funds[i]["asset_class"] for i in order],
                        "Weight (%)": percent(100 * w[order]),
                        "Value (USD)": [f"{capital * w[i]:,.0f}" for i in order],
                        "Predicted volatility (% p.a.)": percent(vol[order])})
    cash = 1 - w.sum()
    if cash > 1e-6:
        out.loc[len(out)] = ["Cash", "T-bill", f"{100 * cash:.2f}", f"{capital * cash:,.0f}", f"{0:.2f}"]
    table(out, "rt words")


def outcome(p: dict, w: np.ndarray, row: int, capital: float) -> None:
    """The month that followed, for the same holdings."""
    data, H = load_app(), load_config()["horizon"]
    st.subheader("What actually happened")
    if row + H >= len(data["R"]):
        st.caption("The following month is not yet in the data.")
        return
    real = run_portfolio({**p, "strategy": "custom", "custom": w}, row, row + H, capital, False)["log"][0]
    color = GREEN if real["pnl"] >= 0 else RED
    figures([("Period", f"{day(row)} – {day(row + H)}"),
             ("Realised volatility (p.a.)", f"{real['real_vol']:.2f}%"),
             ("Profit or loss", f'<font color="{color}">USD {real["pnl"]:+,.0f}</font>'),
             ("Loss beyond predicted VaR", "Yes" if real["breach"] else "No")])


def suggestion(sigma: np.ndarray, w: np.ndarray, capped: bool) -> None:
    """The minimum-variance alternative from the same forecast."""
    tickers = load_config()["tickers"]
    st.subheader("Suggestion: minimum variance")
    st.caption("An illustration from the chosen risk model for the same date, not investment advice.")
    best = engine.strategy_weights("min_variance", sigma, cap=cap_rule(capped))
    figures([("Predicted volatility, suggestion", f"{engine.annual_vol(sigma, best):.2f}%"),
             ("Predicted volatility, your portfolio", f"{engine.annual_vol(sigma, w):.2f}%")])
    order = [i for i in np.argsort(-best) if best[i] > 5e-4]
    table(pd.DataFrame({"Fund": [tickers[i] for i in order], "Suggested weight (%)": percent(100 * best[order]),
                        "Your weight (%)": percent(100 * w[order])}))
    st.button("Use this portfolio", on_click=adopt, args=(best,))


def portfolio_page() -> None:
    """The risk the chosen model predicts for this portfolio over the next month."""
    cfg, s = load_config(), st.session_state
    st.title("Portfolio Risk")
    require_valid_weights()
    tickers, H, level = cfg["tickers"], cfg["horizon"], cfg["simulator"]["var_level"]
    row, capital, p = test_row(s["asof"]), s["capital"], settings()
    sigma, w = sigma_at(p["model"], row), target_weights(p, row)
    risk = engine.risk_figures(w, sigma, capital, H, level)
    st.markdown(f"{STRATEGY_NAMES[p['strategy']]} · risk model: {NAMES[p['model']]} · next {H} trading days")
    figures([("Annualised volatility", f"{risk['ann_vol']:.2f}%"),
             (f"1-month {level:.0%} value-at-risk", f"USD {risk['var']:,.0f}"),
             (f"1-month {level:.0%} expected shortfall", f"USD {risk['es']:,.0f}"),
             ("Effective number of funds", f"{risk['effective_funds']:.1f}")])

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Holdings")
        holdings_table(w, sigma, capital)
    with right:
        st.subheader("Risk contribution by fund")
        show = w > 5e-4
        chart(sorted_bars([t for t, k in zip(tickers, show) if k], 100 * risk["contribution"][show], NAVY,
                          "Share of portfolio variance (%)"), 120 + 26 * int(show.sum()))
        st.subheader("Same portfolio, five risk models")
        vols = np.array([engine.annual_vol(sigma_at(m, row), w) for m in MODELS])
        chart(sorted_bars([SHORT[m] for m in MODELS], vols, [COLORS[m] for m in MODELS],
                          "Predicted volatility (% p.a.)"), 260)
    outcome(p, w, row, capital)
    suggestion(sigma, w, s["capped"])


# ---------- page 2 ----------

def correlation(model: str, row: int) -> np.ndarray:
    """Correlations implied by one forecast."""
    sigma = sigma_at(model, row)
    d = np.sqrt(np.diag(sigma))
    return sigma / np.outer(d, d)


def date_steps(row: int) -> None:
    """Walk through the rebalance dates to watch the risk map change."""
    data = load_app()
    rows = data["test_rows"][::load_config()["horizon"]]
    left, middle, right = st.columns([1, 2, 1])
    for col, label, pick in ((left, "Previous rebalance date", rows[rows < row][-1:]),
                             (right, "Next rebalance date", rows[rows > row][:1])):
        col.button(label, disabled=not len(pick), width="stretch", on_click=set_asof,
                   args=(data["dates"][pick[0]].date() if len(pick) else None,))
    middle.markdown(f"<div style='text-align:center'>Forecast made on <b>{day(row)}</b></div>", unsafe_allow_html=True)


def riskmap_page() -> None:
    """What the model expects for each fund and for how they move together."""
    cfg, s = load_config(), st.session_state
    st.title("Market Risk Map")
    tickers, row, model = cfg["tickers"], test_row(s["asof"]), s["model"]
    date_steps(row)

    st.subheader("Volatility by fund")
    groups = [f["asset_class"] for f in load_app()["meta"]["funds"]]
    fig = go.Figure()
    for m in dict.fromkeys(["model", "ewma", "dcc_garch", model]):
        fig.add_bar(y=[groups, tickers], x=np.sqrt(np.diag(sigma_at(m, row)) * YEAR), name=NAMES[m], orientation="h",
                    marker_color=COLORS[m], hovertemplate="%{x:.2f}% p.a.")
    fig.update_layout(barmode="group", xaxis_title="Annualised volatility (% p.a.)", legend_traceorder="normal")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=True, gridcolor="#E6E6E1")
    chart(fig, 820)

    st.subheader("Correlation forecast")
    minus = st.toggle("Show model minus EWMA (the part the network learned)")
    z = correlation("model", row) - correlation("ewma", row) if minus else correlation(model, row)
    top = float(np.abs(z).max()) if minus else 1.0
    fig = go.Figure(go.Heatmap(z=z, x=tickers, y=tickers, zmin=-top, zmax=top, xgap=1, ygap=1,
                               colorscale=[[0, SLATE], [0.5, "#FFFFFF"], [1, RED]],
                               colorbar_title="Difference" if minus else "Correlation",
                               hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False, scaleanchor="x")
    chart(fig, 640, f"Model shown: {NAMES['model' if minus else model]}.")

    st.subheader("Volatility correction")
    ewma, corrected = (np.sqrt(np.diag(sigma_at(m, row)) * YEAR) for m in ("ewma", "model"))
    factor = corrected / ewma
    order = np.argsort(-np.abs(np.log(factor)))
    table(pd.DataFrame({"Fund": np.array(tickers)[order], "EWMA volatility (% p.a.)": percent(ewma[order]),
                        "Model volatility (% p.a.)": percent(corrected[order]),
                        "Correction factor": [f"{v:.3f}" for v in factor[order]]}))


# ---------- page 3 ----------

def benchmark_name(model: str) -> str:
    """Label of a minimum-variance benchmark."""
    return f"Minimum variance · {SHORT[model]}"


def benchmarks() -> dict:
    """Name -> (changes to the user's settings, colour, line style)."""
    out = {"Equal weight": ({"strategy": "equal_weight"}, COLORS["equal_weight"], "dash")}
    for m in MODELS:
        out[benchmark_name(m)] = ({"model": m, "strategy": "min_variance"}, COLORS[m],
                                  "dot" if m == "model" else "solid")
    return out


def run_simulation() -> None:
    """Simulate the portfolio and its benchmarks once, on the button."""
    s, cfg = st.session_state, load_config()
    start, end = test_row(s["sim_start"]), test_row(s["sim_end"])
    weights_ok = s["strategy"] != "custom" or abs(s["custom"].sum() - 100) <= 0.01
    if end <= start or not weights_ok:
        s.pop("sim", None)
        return
    p = settings()
    runs = [("Your portfolio", NAVY, "solid", run_portfolio(p, start, end, s["capital"], s["rebalance"]))]
    for name in s["benchmarks"]:
        change, color, dash = benchmarks()[name]
        runs.append((name, color, dash, run_portfolio({**p, **change}, start, end, s["capital"], s["rebalance"])))
    how = f"every {cfg['horizon']} days" if s["rebalance"] else "buy and hold"
    s["sim"] = {"runs": runs, "text": f"{day(start)} to {day(end)} · {STRATEGY_NAMES[p['strategy']]} · "
                f"{NAMES[p['model']]} · {how} · USD {s['capital']:,.0f}"}


def jump() -> None:
    """A click on a log row moves the as-of date there."""
    s = st.session_state
    rows = s["log"]["selection"]["rows"]
    if rows:
        set_asof(load_app()["dates"][s["sim"]["runs"][0][3]["log"][rows[0]]["row"]].date())


def path_line(fig: go.Figure, run: tuple, y: np.ndarray, hover: str) -> None:
    """One portfolio's line, in its fixed colour."""
    name, color, dash, out = run
    fig.add_scatter(x=load_app()["dates"][out["rows"]], y=y, name=name, mode="lines", hovertemplate=hover,
                    line=dict(color=color, dash=dash, width=2.2 if name == "Your portfolio" else 1.2))


def value_chart(runs: list, level: float) -> go.Figure:
    """Portfolio values with the predicted range of the user's portfolio and the days below it."""
    mine = runs[0][3]
    low, high = engine.band(mine, level)
    x = load_app()["dates"][mine["rows"][1:]]
    fig = go.Figure()
    fig.add_scatter(x=x, y=low, line=dict(width=0, shape="hv"), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=x, y=high, line=dict(width=0, shape="hv"), fill="tonexty", fillcolor="rgba(62,92,118,0.16)",
                    name="Predicted range (your portfolio)", hoverinfo="skip")
    for run in runs:
        path_line(fig, run, run[3]["values"], "USD %{y:,.0f}")
    below = mine["values"][1:] < low
    fig.add_scatter(x=x[below], y=mine["values"][1:][below], mode="markers", name="Below predicted range",
                    marker=dict(color=RED, size=5), hovertemplate="USD %{y:,.0f}")
    fig.update_layout(yaxis_title="Portfolio value (USD)", hovermode="x unified", xaxis_hoverformat="%d %b %Y")
    return fig


def drawdown_chart(runs: list) -> go.Figure:
    """Fall from the running peak."""
    fig = go.Figure()
    for run in runs:
        v = run[3]["values"]
        path_line(fig, run, 100 * (v / np.maximum.accumulate(v) - 1), "%{y:.2f}%")
    fig.update_layout(yaxis_title="Drawdown (%)", hovermode="x unified", xaxis_hoverformat="%d %b %Y")
    return fig


def mark_events(fig: go.Figure, first: pd.Timestamp, last: pd.Timestamp) -> go.Figure:
    """Shade the known stress episodes that fall inside the simulated period."""
    for name, start, end in load_config()["simulator"]["events"]:
        a, b = max(pd.Timestamp(start), first), min(pd.Timestamp(end), last)
        if a < b:
            fig.add_vrect(x0=a, x1=b, fillcolor=GREY, opacity=0.12, line_width=0, annotation_text=name,
                          annotation_position="top left", annotation_font_size=11)
    return fig


def summary_table(runs: list, level: float) -> None:
    """One row per portfolio."""
    rows = []
    for name, _, _, out in runs:
        m = engine.summary(out, load_app()["rf"], level)
        rows.append({"Portfolio": name, "Final value (USD)": f"{m['final_value']:,.0f}",
                     "Annualised return (%)": f"{m['ann_return']:.2f}",
                     "Annualised volatility (%)": f"{m['ann_vol']:.2f}", "Sharpe ratio": f"{m['sharpe']:.2f}",
                     "Maximum drawdown (%)": f"{m['max_drawdown']:.2f}", "Worst month (%)": f"{m['worst_month']:.2f}",
                     "VaR breaches / expected": f"{m['breaches']} / {m['expected_breaches']:.1f}",
                     "Average turnover (%)": f"{m['turnover']:.1f}"})
    table(pd.DataFrame(rows))


def rebalance_log(out: dict) -> None:
    """Predicted against realised, one row per rebalance date."""
    dates = load_app()["dates"]
    log = pd.DataFrame([{"Date": dates[e["row"]], "Predicted volatility (%)": e["pred_vol"],
                         "Realised volatility (%)": e["real_vol"], "Profit or loss (USD)": round(e["pnl"]),
                         "VaR breach": {True: "Yes", False: "No", None: "part period"}[e["breach"]]}
                        for e in out["log"]])
    st.dataframe(log.style.map(lambda v: f"color: {GREEN if v >= 0 else RED}", subset=["Profit or loss (USD)"]),
                 hide_index=True, width="stretch", key="log", on_select=jump, selection_mode="single-row",
                 column_config={"Date": st.column_config.DateColumn(format="DD MMM YYYY"),
                                "Predicted volatility (%)": st.column_config.NumberColumn(format="%.2f"),
                                "Realised volatility (%)": st.column_config.NumberColumn(format="%.2f"),
                                "Profit or loss (USD)": st.column_config.NumberColumn(format="localized")})
    st.caption("Select a row to set the as-of date, then open Portfolio Risk or Market Risk Map.")


def simulation_page() -> None:
    """Run the portfolio through history and compare predicted with realised risk."""
    cfg, s = load_config(), st.session_state
    st.title("Simulation")
    require_valid_weights()
    level = cfg["simulator"]["var_level"]
    first, last = test_span()
    a, b, c = st.columns([1, 1, 3])
    a.date_input("Start date", min_value=first, max_value=last, key="sim_start", format="DD/MM/YYYY")
    b.date_input("End date", min_value=first, max_value=last, key="sim_end", format="DD/MM/YYYY")
    c.multiselect("Benchmarks (up to two)", list(benchmarks()), max_selections=2, key="benchmarks")
    st.button("Run simulation", type="primary", on_click=run_simulation)
    if "sim" not in s:
        st.caption("Set the portfolio in the sidebar, choose a start date before the end date, and press Run simulation.")
        return
    runs = s["sim"]["runs"]
    span = load_app()["dates"][runs[0][3]["rows"][[0, -1]]]
    st.markdown(f"Results for {s['sim']['text']}")
    st.subheader("Portfolio value")
    chart(mark_events(value_chart(runs, level), *span), 440,
          f"Range: each period's starting value ± the one-sided {level:.0%} Gaussian quantile of the "
          f"{cfg['horizon']}-day forecast volatility.")
    st.subheader("Drawdown")
    chart(mark_events(drawdown_chart(runs), *span), 300)
    st.subheader("Summary")
    summary_table(runs, level)
    st.caption(f"Month: a full holding period of {cfg['horizon']} trading days. A breach is a loss beyond the "
               f"{level:.0%} value-at-risk predicted at its start.")
    st.subheader("Rebalance log, your portfolio")
    rebalance_log(runs[0][3])


# ---------- page 4 ----------

def model_page() -> None:
    """What the model is and how it scored against the strongest baseline."""
    st.title("About the Model")
    st.markdown("A small Transformer trained on 2007–2015 data. It starts from the standard EWMA estimate of next "
                "month's risk, raises or lowers each fund's volatility where recent behaviour calls for it, and "
                "blends EWMA's correlations between funds with its own view. The forecast is the average of three "
                "separately trained copies.")
    image = APP / "architecture.jpg"
    if image.exists():
        st.image(str(image), width=820)
    else:
        st.caption(f"Architecture figure not found. Copy report/figures/architecture.jpg to {image}.")
    figures([("Learned parameters", f"{load_app()['meta']['n_parameters']:,}")])
    st.subheader("Against DCC-GARCH")
    runs = load_csv("experiments/runs_overview.csv").set_index("run")
    val_model = runs.loc[[f"gate50_s{k}" for k in load_config()["train"]["seeds"]], "best_val_nll"].mean()
    val = load_csv("results/scores.csv", index_col=0)
    test = load_csv("reports/test_results/forecast_scores.csv", index_col=0)
    table(pd.DataFrame({"Period": ["Validation NLL", "Test NLL"],
                        "Model": [f"{val_model:.2f}", f"{test.loc['tf_corr', 'mean_nll']:.2f}"],
                        "DCC-GARCH": [f"{val.loc['dcc_garch', 'mean_nll']:.2f}",
                                      f"{test.loc['dcc_garch', 'mean_nll']:.2f}"]}))
    st.caption("Gaussian negative log-likelihood of the next month's returns; lower is better. "
               "Model: mean of the three seeds' scores.")


def main() -> None:
    """Shared header and controls, then the selected page."""
    st.set_page_config(page_title="Portfolio Risk Simulator", layout="wide")
    st.html(CSS)
    if not (APP / "returns.npz").exists():
        st.error("data/app/ is missing. Run: python -m pipeline.interface.precompute")
        st.stop()
    init_state()
    page = st.navigation([st.Page(portfolio_page, title="Portfolio Risk", default=True),
                          st.Page(riskmap_page, title="Market Risk Map", url_path="riskmap"),
                          st.Page(simulation_page, title="Simulation", url_path="simulation"),
                          st.Page(model_page, title="About the Model", url_path="model")])
    sidebar()
    s = st.session_state
    st.html(f'<div class="strip"><b>Portfolio Risk Simulator</b><span>As of {day(test_row(s["asof"]))} · '
            f'Portfolio value USD {s["capital"]:,.0f}</span></div>')
    page.run()


if __name__ == "__main__":
    main()
