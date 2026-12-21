"""Portfolio Risk Simulator: build a portfolio, check its predicted risk, run it through the test period.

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
          "historical": GREY, "equal_weight": GREY}
MODELS = ["model", "dcc_garch", "ewma", "ledoit_wolf", "historical"]
SHORT = {"model": "Transformer", "dcc_garch": "DCC-GARCH", "ewma": "EWMA", "ledoit_wolf": "Ledoit–Wolf",
         "historical": "Historical"}
MODEL_NOTES = """**Transformer**: this project's model. **DCC-GARCH** (dynamic conditional correlation): a standard
statistical model of changing volatility and correlation. **EWMA** (exponentially weighted moving average): recent days
count more. **Ledoit–Wolf**: the last three months, with the noise shrunk. **Historical**: the last three months as they
were."""
STEPS = ["1 Build", "2 Check risk", "3 Simulate"]
NONE = "None"
FONT = "'Source Sans 3', 'Source Sans Pro', 'Source Sans', sans-serif"
CSS = """<style>
#MainMenu, footer, .stAppDeployButton, [data-testid="stDecoration"], [data-testid="stMainMenu"] {display: none}
h1 {font-family: 'Source Serif 4', 'Source Serif Pro', 'Source Serif', Georgia, serif; font-weight: 600; color: #0B2545}
.block-container {padding-top: 3.5rem; padding-bottom: 1rem; max-width: 1100px}
[data-testid="stMain"] [data-testid="stVerticalBlock"] {gap: .55rem}
h2, h3 {padding: .3rem 0 0}
[data-testid="stMetricLabel"] p {white-space: normal}
.stButton button p {white-space: normal; overflow: visible; text-overflow: clip}
@media (max-width: 1300px) {      /* laptops: preset buttons three to a row, the chart under the holdings */
  [data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6)) > [data-testid="stColumn"] {min-width: 30%}
  [data-testid="stMain"] [data-testid="stHorizontalBlock"]:has([data-testid="stDataFrame"]) > [data-testid="stColumn"] {min-width: 100%}
}
.strip {display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px;
        border-bottom: 2px solid #0B2545; padding-bottom: 4px; color: #0B2545; font-variant-numeric: tabular-nums}
.strip b {font-size: 1.15rem}
.strip .steps span {color: #8C8C8C; padding: 0 6px}
.strip .steps span.on {color: #0B2545; font-weight: 700; border-bottom: 2px solid #0B2545}
.headline {font-size: 1.3rem; line-height: 1.5; margin: 4px 0 8px}
table.rt {border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: .9rem}
table.rt th, table.rt td {border: 0; border-bottom: 1px solid #D9D9D4; padding: 3px 10px; text-align: right}
table.rt th {border-bottom: 1px solid #1B1F24; font-weight: 600}
table.rt th:first-child, table.rt td:first-child {text-align: left}
</style>"""

pio.templates["desk"] = go.layout.Template(layout=dict(
    font=dict(family=FONT, color="#1B1F24", size=13), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
    colorway=[NAVY, SLATE], separators=".,", margin=dict(l=10, r=10, t=44, b=10),
    legend=dict(orientation="h", x=0, y=1, yref="container", yanchor="top", title_text=""),
    xaxis=dict(showgrid=False, zeroline=False, linecolor="#D9D9D4", automargin=True),
    yaxis=dict(gridcolor="#E6E6E1", zeroline=False, automargin=True)))


# ---------- data and portfolio ----------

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
    """The forecast made at the close of one day, in float64; after the last forecast day, the last one."""
    data = load_app()
    row = min(row, int(data["test_rows"][-1]))
    return data["tables"][model][data["table_of_row"][row]].astype(np.float64)


def test_row(date) -> int:
    """Latest test day on or before a date; earlier days can never be chosen."""
    data = load_app()
    rows = data["test_rows"]
    k = data["dates"][rows].searchsorted(pd.Timestamp(date), side="right") - 1
    return int(rows[max(k, 0)])


def date_of(row: int):
    """Calendar date of a returns row."""
    return load_app()["dates"][row].date()


def day(row: int) -> str:
    """Date of a returns row as shown everywhere."""
    return f"{date_of(row):%d %b %Y}"


def end_row(date) -> int:
    """Latest day of data on or before a date: a simulation can run past the last forecast day."""
    return int(load_app()["dates"].searchsorted(pd.Timestamp(date), side="right")) - 1


def rebalance_rows() -> np.ndarray:
    """Every month's first test day, for the date stepper and quick picks."""
    return load_app()["test_rows"][::load_config()["horizon"]]


def cap_rule(capped: bool) -> tuple | None:
    """(max per fund, bond positions, max in bonds) from the config, or no cap."""
    cfg = load_config()
    pf = cfg["portfolio"]
    group = [cfg["tickers"].index(t) for t in pf["bond_group"]]
    return (pf["max_weight"], group, pf["bond_group_max"]) if capped else None


def settings() -> dict:
    """The user's portfolio, as one value the pages and the simulation share."""
    s = st.session_state
    return {"model": s["model"], "strategy": "risk_target" if s["scale_target"] else s["strategy"],
            "custom": s["custom"] / 100, "cap": cap_rule(s["capped"]), "target_vol": s["target"]}


def target_weights(p: dict, row: int) -> np.ndarray:
    """The portfolio's weights from the forecast of that day."""
    return engine.strategy_weights(p["strategy"], sigma_at(p["model"], row), p["custom"], p["cap"], p["target_vol"])


def run_portfolio(p: dict, start: int, end: int, capital: float, rebalance: bool) -> dict:
    """Simulate one portfolio between two days."""
    data, cfg = load_app(), load_config()
    return engine.simulate(data["R"], data["rf"], lambda t: sigma_at(p["model"], t), lambda t: target_weights(p, t),
                           start, end, cfg["horizon"], capital, rebalance, cfg["simulator"]["var_level"],
                           cfg["trading_cost"])


def weights_ok() -> bool:
    """Typed weights must be a full portfolio before any risk figure means something."""
    s = st.session_state
    return s["scale_target"] or s["strategy"] != "custom" or abs(s["custom"].sum() - 100) <= 0.01


def signature() -> tuple:
    """The portfolio a result belongs to; the as-of date is left out, as a simulation does not depend on it."""
    s = st.session_state
    return (s["capital"], s["model"], s["rebalance"], s["capped"], s["scale_target"],
            s["target"], s["strategy"], s["custom"].tobytes())


# ---------- state changes (button and widget callbacks) ----------

def init_state() -> None:
    """Defaults, and keep the values of controls that are not on screen."""
    cfg, s = load_config(), st.session_state
    rows = load_app()["test_rows"]
    if "custom" not in s:
        s["version"] = 0
        choose("Balanced 60/40")
    defaults = {"capital": float(cfg["simulator"]["capital"]), "asof": date_of(rows[-1]), "model": "model",
                "rebalance": True, "capped": False, "target": float(cfg["portfolio"]["risk_target_default"]),
                "sim_start": date_of(rows[0]), "sim_end": date_of(rows[-1]), "bench": "Equal weight", "bench2": NONE,
                "all_vol": False, "all_corr": False, "minus": False}
    for key, value in defaults.items():
        s[key] = s.get(key, value)   # re-assigning stops Streamlit dropping values of controls not drawn last run


def set_custom(weights_pct: np.ndarray, name: str = "Custom") -> None:
    """The user now holds these typed weights; rebuild the editor around them."""
    s = st.session_state
    s.update(strategy="custom", preset=name, scale_target=False, custom=weights_pct)
    s["listed"] = [int(i) for i in np.flatnonzero(weights_pct > 0)]
    s["version"] += 1


def choose(name: str) -> None:
    """Start from a preset."""
    tickers = load_config()["tickers"]
    strategy, weights = engine.PRESETS[name]
    set_custom(np.array([float(weights.get(t, 0)) for t in tickers]), name)
    st.session_state["strategy"] = strategy


def apply_edits(shown: list, base: np.ndarray) -> None:
    """Editing or deleting a row of the holdings turns the portfolio into a custom one."""
    s = st.session_state
    change = s[f"editor{s['version']}"]
    weights = base.copy()
    for row, values in change["edited_rows"].items():
        if "Weight (%)" in values:
            weights[shown[int(row)]] = max(values["Weight (%)"] or 0.0, 0.0)
    removed = [shown[i] for i in change["deleted_rows"]]
    removed += [shown[int(r)] for r, v in change["edited_rows"].items() if v.get("Weight (%)") == 0]
    weights[removed] = 0.0
    set_custom(weights)
    s["listed"] = [i for i in shown if i not in removed]


def add_fund(shown: list, base: np.ndarray) -> None:
    """Put another fund in the holdings, at zero until the user types a weight."""
    s = st.session_state
    if s["add"] is not None:
        set_custom(base)
        s["listed"] = [*shown, s["add"]]
        s["add"] = None


def scale_to_full(base: np.ndarray) -> None:
    """Make the typed weights add up to 100%."""
    if base.sum() > 0:
        set_custom(base * 100 / base.sum())


def set_asof(date) -> None:
    """Move the as-of date from a button."""
    st.session_state["asof"] = date


def open_month() -> None:
    """A month picked in the rebalance log opens in step 2."""
    s = st.session_state
    if s["month"] is not None:
        set_asof(date_of(s["month"]))
        s["go_to_risk"] = True


# ---------- page pieces ----------

def table(df: pd.DataFrame) -> None:
    """A ruled table with right-aligned tabular figures."""
    st.html(df.to_html(index=False, classes="rt", border=0))


def chart(fig: go.Figure, height: int, note: str = "") -> None:
    """One chart style everywhere, with a research-note source line."""
    fig.update_layout(template="desk", height=height)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
    data = load_app()
    test = data["dates"][data["test_rows"]]
    st.caption(f"Source: Yahoo Finance; model forecasts. Test period {test[0].year}–{test[-1].year}. {note}")


def key_figures(items: list) -> None:
    """Plain label, value, technical term in small grey text, explanation in the tooltip."""
    for col, (label, value, term, tip) in zip(st.columns(len(items)), items):
        col.metric(label, value, help=tip)
        col.caption(term)


def bars(labels: list, values: np.ndarray, color, axis: str) -> go.Figure:
    """Horizontal bars, largest on top."""
    order = np.argsort(values)
    fig = go.Figure(go.Bar(x=values[order], y=np.array(labels)[order], orientation="h",
                           marker_color=color if isinstance(color, str) else list(np.array(color)[order]),
                           text=[f"{v:.1f}" for v in values[order]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    low, high = min(values.min(), 0), max(values.max(), 0)
    room = 0.12 * (high - low)                               # room for the labels, also left of negative bars
    fig.update_xaxes(range=[low - (room if low < 0 else 0), high + room])
    fig.update_layout(xaxis_title=axis)
    fig.update_yaxes(showgrid=False)
    return fig


def strip(current: str) -> None:
    """Product name, where the user is, and what they hold."""
    s = st.session_state
    steps = "—".join(f'<span class="{"on" if step == current else ""}">{step}</span>' for step in STEPS)
    name = f"Target risk {s['target']:g}%" if s["scale_target"] else s["preset"]
    st.html(f'<div class="strip"><b>Portfolio Risk Simulator</b><span class="steps">{steps}</span>'
            f'<span>{name} · USD {s["capital"]:,.0f} · as of {day(test_row(s["asof"]))}</span></div>')


def advanced() -> None:
    """Choices most users never need."""
    cfg, s = load_config(), st.session_state
    with st.sidebar.expander("Advanced settings"):
        st.selectbox("Risk model", MODELS, format_func=NAMES.get, key="model",
                     help="The method used to predict how the funds move and move together (covariance forecast).")
        st.caption("The model used for forecasts and for the lowest-risk mix. The default is this project's model.")
        st.radio("Rebalancing", [True, False], key="rebalance",
                 format_func=lambda v: "Every month (21 trading days)" if v else "Buy and hold")
        pf = cfg["portfolio"]
        caps = {False: "No cap", True: f"{pf['max_weight']:.0%} per fund, {pf['bond_group_max']:.0%} bonds"}
        st.radio("Lowest-risk mix: weight cap", [False, True], format_func=caps.get, key="capped")
        st.toggle("Scale to a target risk (holds cash)", key="scale_target",
                  help="Replaces your holdings with the lowest-risk mix, scaled down with cash to the target. "
                       "An illustration, not investment advice.")
        if s["scale_target"]:
            low, high = pf["risk_target_range"]
            st.slider("Target yearly fluctuation (%)", float(low), float(high), step=0.5, key="target")
        st.selectbox("Second benchmark", [NONE, *benchmarks()], key="bench2")


def require_portfolio(pages: dict) -> None:
    """Steps 2 and 3 need a complete portfolio."""
    if not weights_ok():
        st.markdown("**Your weights do not add up to 100% yet.**")
        if st.button("← Back to step 1"):
            st.switch_page(pages["build"])
        st.stop()


# ---------- step 1 ----------

def holdings_editor(w: np.ndarray) -> None:
    """Only the funds held, editable; w is what is shown, as fractions."""
    cfg, s = load_config(), st.session_state
    funds = load_app()["meta"]["funds"]
    computed = s["scale_target"] or s["strategy"] != "custom"
    shown = [int(i) for i in np.flatnonzero(w > 5e-4)] if computed else s["listed"]
    base = 100 * w
    st.data_editor(
        pd.DataFrame({"Fund": [f"{funds[i]['ticker']} — {funds[i]['name']}" for i in shown],
                      "Asset class": [funds[i]["asset_class"] for i in shown],
                      "Weight (%)": [float(base[i]) for i in shown],
                      "Value (USD)": [f"{s['capital'] * w[i]:,.0f}" for i in shown]}),
        hide_index=True, num_rows="delete", disabled=["Fund", "Asset class", "Value (USD)"],
        key=f"editor{s['version']}", on_change=apply_edits, args=(shown, base), width="stretch",
        column_config={"Weight (%)": st.column_config.NumberColumn(format="%.2f")})
    others = [i for i in range(len(cfg["tickers"])) if i not in shown]
    st.selectbox("Add a fund", others, index=None, key="add", placeholder="Choose a fund to add",
                 format_func=lambda i: f"{funds[i]['ticker']} — {funds[i]['name']} ({funds[i]['asset_class']})",
                 on_change=add_fund, args=(shown, base))
    cash = 100 - base.sum()
    st.markdown(f"**Total {base.sum():.2f}%**" + (f" · cash {cash:.2f}%" if s["scale_target"] else ""))
    if not weights_ok():
        st.markdown(f"The weights must add up to 100% before you go on (now {base.sum():.2f}%).")
        st.button("Scale to 100%", on_click=scale_to_full, args=(base,))


def capital_and_date() -> None:
    """How much, and on which day of the test period."""
    cfg = load_config()
    rows = load_app()["test_rows"]
    left, right = st.columns(2)
    left.number_input("Capital (USD)", min_value=1.0, step=10000.0, format="%.0f", key="capital")
    right.date_input("As-of date", min_value=date_of(rows[0]), max_value=date_of(rows[-1]), key="asof",
                     format="DD/MM/YYYY", help="The day you look at the portfolio; only data up to it is used.")
    covid = test_row(cfg["simulator"]["covid_date"])
    year = cfg["simulator"]["events"][1][1].year
    shock = next(int(r) for r in rebalance_rows() if date_of(r).year == year)
    picks = [(f"Just before the Covid crash ({day(covid)})", covid),
             (f"Start of the {year} rate shock", shock), ("Latest available", int(rows[-1]))]
    for col, (label, row) in zip(st.columns(3), picks):
        col.button(label, on_click=set_asof, args=(date_of(row),), width="stretch")


def build_page(pages: dict) -> None:
    """Choose a starting point, adjust it, pick capital and date."""
    cfg, s = load_config(), st.session_state
    st.title("Build your portfolio")
    rows = load_app()["test_rows"]
    st.markdown("See how much a portfolio of funds is expected to move over the next month, then run it forward "
                f"through history. It covers only the test period {date_of(rows[0]).year}–{date_of(rows[-1]).year}, "
                "which the model never saw during training or tuning.")
    st.caption("Illustration, not investment advice.")
    st.subheader("Choose a starting point")
    for col, name in zip(st.columns(len(engine.PRESETS)), engine.PRESETS):
        chosen = name == s["preset"] and not s["scale_target"]
        col.button(name, on_click=choose, args=(name,), width="stretch", type="primary" if chosen else "secondary")

    p = settings()
    w = target_weights(p, test_row(s["asof"]))
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Holdings")
        holdings_editor(w)
    with right:
        st.subheader("By asset class")
        groups = pd.Series(100 * w, index=[f["asset_class"] for f in load_app()["meta"]["funds"]])
        groups = groups.groupby(level=0).sum()
        groups = groups[groups > 0.05]
        if len(groups):
            chart(bars(list(groups.index), groups.to_numpy(), NAVY, "Weight (%)"), 100 + 34 * len(groups))
        if p["strategy"] in ("min_variance", "risk_target"):
            st.caption(f"Computed by the {SHORT[p['model']]} model from the forecast of {day(test_row(s['asof']))}; "
                       f"recomputed every {cfg['horizon']} trading days in the simulation.")
    st.subheader("Capital and date")
    capital_and_date()
    if st.button("Check the risk →", type="primary", disabled=not weights_ok()):
        st.switch_page(pages["risk"])


# ---------- step 2 ----------

def date_stepper(row: int) -> None:
    """Walk month by month through the rebalance dates."""
    rows = rebalance_rows()
    left, middle, right = st.columns([1, 2, 1])
    for col, label, pick in ((left, "Previous month", rows[rows < row][-1:]), (right, "Next month", rows[rows > row][:1])):
        col.button(label, disabled=not len(pick), width="stretch", on_click=set_asof,
                   args=(date_of(pick[0]) if len(pick) else None,))
    middle.markdown(f"<div style='text-align:center'>Forecast made on <b>{day(row)}</b></div>", unsafe_allow_html=True)


def outcome(p: dict, w: np.ndarray, row: int) -> None:
    """The month that followed, shown only on request."""
    cfg, s = load_config(), st.session_state
    H, level = cfg["horizon"], cfg["simulator"]["var_level"]
    shown_for = (row, signature())
    if s.get("revealed") != shown_for:
        if st.button("Reveal what happened"):
            s["revealed"] = shown_for
            st.rerun()
        return
    if row + H >= len(load_app()["R"]):
        st.caption("The following month is not yet in the data.")
        return
    out = run_portfolio({**p, "strategy": "custom", "custom": w}, row, row + H, s["capital"], False)
    real = out["log"][0]
    color = GREEN if real["pnl"] >= 0 else RED
    st.subheader(f"What happened, {day(row)} – {day(row + H)}")
    st.markdown(f"<div class='headline'>Result <b style='color:{color}'>USD {real['pnl']:+,.0f}</b>, with a yearly "
                f"fluctuation of <b>{real['real_vol']:.1f}%</b>. The loss was {'' if real['breach'] else 'not '}worse "
                "than the bad-month estimate.</div>", unsafe_allow_html=True)
    rows, low, high = engine.cone(out, H, level)
    fig = cone_figure(rows, low, high)
    fig.add_scatter(x=load_app()["dates"][out["rows"]], y=out["values"], name="Your portfolio",
                    line=dict(color=NAVY, width=2.2), hovertemplate="USD %{y:,.0f}")
    fig.update_layout(yaxis_title="Value (USD)")
    chart(fig, 260)


def lowest_risk_mix(sigma: np.ndarray, w: np.ndarray, capped: bool) -> None:
    """One line of comparison, the weights on demand."""
    tickers = load_config()["tickers"]
    best = engine.strategy_weights("min_variance", sigma, cap=cap_rule(capped))
    st.markdown(f"The lowest-risk mix the model finds for this date: expected yearly fluctuation "
                f"**{engine.annual_vol(sigma, best):.1f}%** (yours: {engine.annual_vol(sigma, w):.1f}%). "
                "An illustration, not investment advice.")
    left, right = st.columns([5, 1])
    mix = np.where(best > 5e-4, best, 0)
    right.button("Use this mix", on_click=set_custom, args=(100 * mix / mix.sum(), "Lowest-risk mix"), width="stretch")
    with left.expander("Show its weights"):
        order = [i for i in np.argsort(-best) if best[i] > 0.005]
        table(pd.DataFrame({"Fund": [tickers[i] for i in order],
                            "Lowest-risk mix (%)": [f"{100 * best[i]:.1f}" for i in order],
                            "Yours (%)": [f"{100 * w[i]:.1f}" for i in order]}))


def correlation(model: str, row: int) -> np.ndarray:
    """Correlations implied by one forecast."""
    sigma = sigma_at(model, row)
    d = np.sqrt(np.diag(sigma))
    return sigma / np.outer(d, d)


def details(p: dict, w: np.ndarray, row: int, risk: dict) -> None:
    """Everything an analyst may want, closed by default."""
    tickers = load_config()["tickers"]
    groups = [f["asset_class"] for f in load_app()["meta"]["funds"]]
    held = [int(i) for i in np.flatnonzero(w > 5e-4)]
    s = st.session_state
    st.subheader("Details for analysts")
    with st.expander("Same portfolio under five risk models"):
        vols = np.array([engine.annual_vol(sigma_at(m, row), w) for m in MODELS])
        chart(bars([SHORT[m] for m in MODELS], vols, [COLORS[m] for m in MODELS],
                   "Expected yearly fluctuation (%)"), 260)
        st.markdown(MODEL_NOTES)
    with st.expander("Forecast volatility by fund"):
        st.toggle("Show all 20 funds", key="all_vol")
        pick = list(range(len(tickers))) if s["all_vol"] else held
        fig = go.Figure()
        for m in dict.fromkeys(["model", "ewma", "dcc_garch", p["model"]]):
            vol = np.sqrt(np.diag(sigma_at(m, row)) * YEAR)
            fig.add_bar(y=[[groups[i] for i in pick], [tickers[i] for i in pick]], x=vol[pick], name=SHORT[m],
                        orientation="h", marker_color=COLORS[m], hovertemplate="%{x:.2f}%")
        fig.update_layout(barmode="group", xaxis_title="Expected yearly fluctuation (%)", legend_traceorder="normal")
        fig.update_yaxes(autorange="reversed", showgrid=False)
        chart(fig, 140 + 40 * len(pick))
    with st.expander("Forecast correlations"):
        st.toggle("Show all 20 funds", key="all_corr")
        st.toggle("Show model minus EWMA (what the network added)", key="minus")
        pick = list(range(len(tickers))) if s["all_corr"] else held
        z = correlation("model", row) - correlation("ewma", row) if s["minus"] else correlation(p["model"], row)
        z = z[np.ix_(pick, pick)]
        top = float(np.abs(z).max()) or 1.0 if s["minus"] else 1.0
        names = [tickers[i] for i in pick]
        fig = go.Figure(go.Heatmap(z=z, x=names, y=names, zmin=-top, zmax=top, xgap=1, ygap=1,
                                   colorscale=[[0, SLATE], [0.5, "#FFFFFF"], [1, RED]],
                                   hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False, scaleanchor="x")
        chart(fig, 520)
    with st.expander("How the model corrected EWMA"):
        st.markdown("The model starts from the EWMA volatility of each fund and multiplies it by a correction factor: "
                    "above 1 it expects more movement than EWMA does, below 1 less.")
        ewma, fixed = (np.sqrt(np.diag(sigma_at(m, row)) * YEAR) for m in ("ewma", "model"))
        factor = fixed / ewma
        order = np.argsort(-np.abs(np.log(factor)))
        table(pd.DataFrame({"Fund": np.array(tickers)[order], "EWMA volatility (% a year)": [f"{v:.2f}" for v in ewma[order]],
                            "Model volatility (% a year)": [f"{v:.2f}" for v in fixed[order]],
                            "Correction factor": [f"{v:.3f}" for v in factor[order]]}))
    with st.expander("Diversification"):
        n = risk["effective_funds"]
        st.markdown(f"Effective number of funds: **{n:.1f}**. The money is spread like holding {n:.1f} equally risky, "
                    "independent funds in equal amounts.")


def risk_page(pages: dict) -> None:
    """One sentence, three figures, one chart; the rest on demand."""
    cfg, s = load_config(), st.session_state
    st.title("Check the risk")
    require_portfolio(pages)
    H, level = cfg["horizon"], cfg["simulator"]["var_level"]
    row, p = test_row(s["asof"]), settings()
    sigma, w = sigma_at(p["model"], row), target_weights(p, row)
    risk = engine.risk_figures(w, sigma, s["capital"], H, level)
    date_stepper(row)
    st.markdown(f"<div class='headline'>{engine.risk_sentence(risk['sigma_h'], risk['var'], s['capital'], level)}</div>",
                unsafe_allow_html=True)
    key_figures([
        ("Expected yearly fluctuation", f"{risk['ann_vol']:.1f}%", "annualised volatility",
         "How much the portfolio's value typically moves over a year, as a percentage."),
        (f"Bad-month loss (1 in {1 / (1 - level):.0f})", f"USD {risk['var']:,.0f}", f"{level:.0%} value-at-risk, {H} days",
         "A loss the model expects to be exceeded in only 1 month out of 20."),
        ("Average loss in those bad months", f"USD {risk['es']:,.0f}", "expected shortfall",
         f"The average loss in the worst {1 - level:.0%} of months.")])
    st.subheader("What drives the risk", help="Each fund's share of the total predicted variance.")
    st.caption("risk contribution")
    held = w > 5e-4
    chart(bars([t for t, k in zip(cfg["tickers"], held) if k], 100 * risk["contribution"][held], NAVY,
               "Share of the portfolio's risk (%)"), 90 + 24 * int(held.sum()),
          "Share of the portfolio's risk from each fund. A negative value means the fund lowers total risk, "
          "acting as a hedge.")
    outcome(p, w, row)
    lowest_risk_mix(sigma, w, s["capped"])
    details(p, w, row, risk)
    if st.button("Simulate from this date →", type="primary"):
        s["sim_start"] = date_of(row)
        st.switch_page(pages["simulate"])


# ---------- step 3 ----------

def benchmarks() -> dict:
    """Name -> changes to the user's settings."""
    out = {"Equal weight": {"strategy": "equal_weight"}}
    for m in MODELS:
        out[f"Lowest-risk mix · {SHORT[m]}"] = {"model": m, "strategy": "min_variance"}
    return out


def simulate(start: int, end: int) -> dict:
    """The portfolio and its benchmarks, computed once per set of inputs."""
    s = st.session_state
    key = (signature(), start, end, s["bench"], s["bench2"])
    if s.get("sim", {}).get("key") != key:
        p, names = settings(), dict.fromkeys(n for n in (s["bench"], s["bench2"]) if n != NONE)
        runs = [("Your portfolio", run_portfolio(p, start, end, s["capital"], s["rebalance"]))]
        runs += [(n, run_portfolio({**p, **benchmarks()[n]}, start, end, s["capital"], s["rebalance"])) for n in names]
        s["sim"] = {"key": key, "runs": runs, "shown": 0}
    return s["sim"]


def play(start: int, end: int, months: int | None) -> None:
    """Reveal one more month, or all of them when months is None."""
    sim = simulate(start, end)
    total = len(sim["runs"][0][1]["log"])
    sim["shown"] = total if months is None else min(sim["shown"] + months, total)


def cone_figure(rows: np.ndarray, low: np.ndarray, high: np.ndarray) -> go.Figure:
    """The predicted range as a light navy band."""
    x = load_app()["dates"][rows]
    fig = go.Figure()
    fig.add_scatter(x=x, y=low, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=x, y=high, line=dict(width=0), fill="tonexty", fillcolor="rgba(11,37,69,0.13)",
                    name="Predicted range", hoverinfo="skip")
    return fig


def value_chart(runs: list) -> go.Figure:
    """Portfolio against benchmark, the predicted range, and the months that broke the estimate."""
    cfg = load_config()
    dates = load_app()["dates"]
    mine = runs[0][1]
    fig = cone_figure(*engine.cone(mine, cfg["horizon"], cfg["simulator"]["var_level"]))
    lines = [dict(color=NAVY, width=2.2), dict(color=GREY, width=1.3, dash="dash"), dict(color=SLATE, width=1.3, dash="dot")]
    for (name, out), line in zip(runs, lines):
        fig.add_scatter(x=dates[out["rows"]], y=out["values"], name=name, line=line, hovertemplate="USD %{y:,.0f}")
    ends = [int(np.searchsorted(mine["rows"], p["row"] + p["days"])) for p in mine["log"] if p["breach"]]
    fig.add_scatter(x=dates[mine["rows"][ends]], y=mine["values"][ends], mode="markers", showlegend=False,
                    marker=dict(color=RED, size=8), name="Bad month", hovertemplate="USD %{y:,.0f}")
    first, last = dates[mine["rows"][[0, -1]]]
    for name, start, end in cfg["simulator"]["events"]:
        a, b = max(pd.Timestamp(start), first), min(pd.Timestamp(end), last)
        if a < b:
            fig.add_vrect(x0=a, x1=b, fillcolor=GREY, opacity=0.12, line_width=0, annotation_text=name,
                          annotation_position="bottom right", annotation_font_size=11)
    fig.update_layout(yaxis_title="Portfolio value (USD)", hovermode="x unified", xaxis_hoverformat="%d %b %Y")
    return fig


def month_card(out: dict) -> None:
    """The last month revealed: what was predicted and what came."""
    level = load_config()["simulator"]["var_level"]
    m = out["log"][-1]
    end_value = m["value"] + m["pnl"]
    half = m["var"] / m["value"] if m["days"] else 0
    verdict = {True: "worse than the bad-month estimate", False: "within the bad-month estimate",
               None: "part month, not counted"}[m["breach"]]
    color = GREEN if m["pnl"] >= 0 else RED
    st.markdown(f"**Month from {day(m['row'])}** · predicted range USD {m['value'] * (1 - half):,.0f} to "
                f"USD {m['value'] * (1 + half):,.0f} · ended at USD {end_value:,.0f} "
                f"(<span style='color:{color}'>{m['pnl']:+,.0f}</span>) · {verdict}.", unsafe_allow_html=True)


def compact_table(stats: list) -> None:
    """Five columns, one row per portfolio."""
    columns = {"Final value (USD)": "What the capital became.", "Return a year (%)": "Average daily return, annualised.",
               "Yearly fluctuation (%)": "Annualised volatility: how much the value typically moves in a year.",
               "Largest fall (%)": "Maximum drawdown: the biggest drop from a previous peak during the period.",
               "Bad months beyond the estimate": "Months whose loss exceeded the 95% value-at-risk predicted for them."}
    frame = pd.DataFrame([[n, f"{m['final_value']:,.0f}", f"{m['ann_return']:.1f}" if m["months"] >= engine.MONTHS_A_YEAR else "under a year", f"{m['ann_vol']:.1f}",
                           f"{m['max_drawdown']:.1f}", f"{m['breaches']} of {m['months']}"] for n, m in stats],
                         columns=["Portfolio", *columns])
    st.dataframe(frame, hide_index=True, width="stretch",
                 column_config={k: st.column_config.TextColumn(help=v) for k, v in columns.items()})


def simulation_details(runs: list, stats: list) -> None:
    """Drawdown, the other statistics and the month-by-month log."""
    dates = load_app()["dates"]
    mine = runs[0][1]
    st.subheader("Details for analysts")
    with st.expander("Falls from the previous peak (drawdown)"):
        fig = go.Figure()
        for (name, out), color in zip(runs, (NAVY, GREY, SLATE)):
            v = out["values"]
            fig.add_scatter(x=dates[out["rows"]], y=100 * (v / np.maximum.accumulate(v) - 1), name=name,
                            line=dict(color=color, width=1.3), hovertemplate="%{y:.2f}%")
        fig.update_layout(yaxis_title="Drawdown (%)", hovermode="x unified", xaxis_hoverformat="%d %b %Y")
        chart(fig, 300)
    with st.expander("Full summary"):
        table(pd.DataFrame([{"Portfolio": n, "Return for the risk taken (Sharpe ratio)": f"{m['sharpe']:.2f}",
                             "Worst month (%)": f"{m['worst_month']:.2f}",
                             "Bad months expected": f"{m['expected_breaches']:.1f}",
                             "Traded at each rebalance (%)": f"{m['turnover']:.1f}"} for n, m in stats]))
    with st.expander("Rebalance log"):
        st.dataframe(pd.DataFrame([{"Month from": day(e["row"]), "Predicted fluctuation (%)": round(e["pred_vol"], 2),
                                    "Actual fluctuation (%)": round(e["real_vol"], 2), "Profit or loss (USD)": round(e["pnl"]),
                                    "Beyond the estimate": {True: "Yes", False: "No", None: "part month"}[e["breach"]]}
                                   for e in mine["log"]]), hide_index=True, width="stretch")
        st.selectbox("Open a month in step 2", [e["row"] for e in mine["log"]], index=None, format_func=day,
                     key="month", on_change=open_month)


def simulation_page(pages: dict) -> None:
    """Run the portfolio through history, month by month or all at once."""
    cfg, s = load_config(), st.session_state
    if s.pop("go_to_risk", False):
        st.switch_page(pages["risk"])
    st.title("Simulate")
    require_portfolio(pages)
    rows = load_app()["test_rows"]
    # a month is needed to simulate: from the latest dates, start at the beginning of the test period instead
    if test_row(s["sim_start"]) > rows[-1] - cfg["horizon"]:
        st.info(f"A simulation needs at least a month of data, so the start date was moved to {day(rows[0])}.")
        s["sim_start"] = date_of(rows[0])
    a, b, c = st.columns([1, 1, 2])
    limits = dict(min_value=date_of(rows[0]), max_value=date_of(rows[-1]), format="DD/MM/YYYY")
    last_day = date_of(len(load_app()["R"]) - 1)
    a.date_input("Start date", key="sim_start", **limits)
    b.date_input("End date", key="sim_end", **{**limits, "max_value": last_day})
    c.selectbox("Compare with", [NONE, *benchmarks()], key="bench")
    start, end = test_row(s["sim_start"]), end_row(s["sim_end"])
    if end - start < cfg["horizon"]:
        st.markdown(f"**Choose an end date at least {cfg['horizon']} trading days after the start date.**")
        return
    if end > rows[-1]:
        st.caption(f"The last forecast was made on {day(rows[-1])}; later days reuse it.")
    current = s.get("sim", {})
    if current.get("key", (None,))[0:3] != (signature(), start, end) or current["key"][3:] != (s["bench"], s["bench2"]):
        s.pop("sim", None)                      # inputs changed: old results must not stay on screen
    left, right, _ = st.columns([1, 1, 2])
    left.button("Play month by month", on_click=play, args=(start, end, 1), width="stretch")
    right.button("Run to the end", type="primary", on_click=play, args=(start, end, None), width="stretch")
    if "sim" not in s:
        return
    sim, level = s["sim"], cfg["simulator"]["var_level"]
    total = len(sim["runs"][0][1]["log"])
    shown = sim["shown"]
    runs = [(n, out if shown == total else engine.truncate(out, shown)) for n, out in sim["runs"]]
    stats = [(n, engine.summary(out, load_app()["rf"], level)) for n, out in runs]
    if shown < total:
        st.button(f"Next month ({shown} of {total} shown)", on_click=play, args=(start, end, 1))
        month_card(runs[0][1])
    st.markdown(f"<div class='headline'>{engine.result_sentence(stats[0][1], s['capital'])}</div>", unsafe_allow_html=True)
    chart(value_chart(runs), 430, "The band is the range the model expected, widening from each rebalance date. "
                                  "A red dot ends a month that lost more than the bad-month estimate.")
    compact_table(stats)
    simulation_details(runs, stats)


# ---------- about ----------

def about_page(pages: dict) -> None:
    """What the model is and how it scored against the strongest baseline."""
    st.title("About")
    st.markdown("A small Transformer trained on 2007–2015 data. It starts from a standard estimate of next month's "
                "risk (EWMA, an average that counts recent days more), raises or lowers each fund's volatility where "
                "recent behaviour calls for it, and blends the correlations between funds with its own view. The "
                "forecast is the average of three separately trained copies.")
    st.image(str(PROJECT_ROOT / "reports" / "interface" / "architecture.jpg"), width=760)
    st.metric("Numbers the model learned", f"{load_app()['meta']['n_parameters']:,}")
    st.subheader("Against DCC-GARCH, a standard statistical risk model")
    runs = load_csv("experiments/runs_overview.csv").set_index("run")
    val_model = runs.loc[[f"gate50_s{k}" for k in load_config()["train"]["seeds"]], "best_val_nll"].mean()
    val = load_csv("results/scores.csv", index_col=0)
    test = load_csv("reports/test_results/forecast_scores.csv", index_col=0)
    table(pd.DataFrame({"Period": ["Validation score (NLL)", "Test score (NLL)"],
                        "This model": [f"{val_model:.2f}", f"{test.loc['tf_corr', 'mean_nll']:.2f}"],
                        "DCC-GARCH": [f"{val.loc['dcc_garch', 'mean_nll']:.2f}",
                                      f"{test.loc['dcc_garch', 'mean_nll']:.2f}"]}))
    st.caption("NLL (negative log-likelihood) measures how surprised a forecast is by the next month's actual returns; "
               "lower is better. The model's figure is the average of its three copies.")


def main() -> None:
    """Navigation, shared header and advanced settings, then the selected page."""
    st.set_page_config(page_title="Portfolio Risk Simulator", layout="wide")
    st.html(CSS)
    if not (APP / "returns.npz").exists():
        st.error("data/app/ is missing. Run: python -m pipeline.interface.precompute")
        st.stop()
    init_state()
    pages = {}
    for key, title, func in (("build", STEPS[0], build_page), ("risk", STEPS[1], risk_page),
                             ("simulate", STEPS[2], simulation_page), ("about", "About", about_page)):
        pages[key] = st.Page(lambda f=func: f(pages), title=title, url_path=key, default=key == "build")
    page = st.navigation(list(pages.values()))
    advanced()
    strip(page.title)
    page.run()


if __name__ == "__main__":
    main()
