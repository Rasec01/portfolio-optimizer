"""
Interactive portfolio optimisation dashboard.

    streamlit run app.py

Maximum Sharpe and minimum variance portfolios, the efficient frontier, a Monte
Carlo cloud of random portfolios, the Capital Market Line, and an optional
out-of-sample check.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import TRADING_DAYS, estimate, load_prices
from src.optimize import efficient_frontier, max_sharpe, min_variance, stats
from src.simulate import capital_market_line, monte_carlo

st.set_page_config(page_title="Portfolio Optimizer", layout="wide")

COLORS = {"Max Sharpe": "#d62728", "Min variance": "#2ca02c", "Equal weight": "#7f7f7f"}


@st.cache_data(show_spinner="Downloading prices...")
def get_prices(tickers: tuple, start: str, csv_bytes):
    if csv_bytes is not None:
        import io
        prices = pd.read_csv(io.BytesIO(csv_bytes), parse_dates=["Date"], index_col="Date")
        return prices.dropna(how="any").sort_index()
    return load_prices(list(tickers), start)


def realised(prices: pd.DataFrame, w: pd.Series, rf: float) -> dict:
    daily = prices.pct_change().dropna() @ w
    ann_ret = (1 + daily).prod() ** (TRADING_DAYS / len(daily)) - 1
    ann_vol = daily.std() * np.sqrt(TRADING_DAYS)
    return {"return": ann_ret, "volatility": ann_vol, "sharpe": (ann_ret - rf) / ann_vol}


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Inputs")
    tickers = st.text_input("Tickers", "SPY EFA EEM AGG GLD VNQ").upper().split()
    start = st.date_input("Start date", pd.Timestamp("2010-01-01")).isoformat()
    upload = st.file_uploader("…or a CSV (Date + one column per asset)", type="csv")
    rf = st.slider("Risk-free rate", 0.0, 0.08, 0.02, 0.0025, format="%.4f")
    max_w = st.slider("Max weight per asset", 0.10, 1.0, 1.0, 0.05)
    shrink = st.checkbox("Ledoit-Wolf shrinkage", True)
    n_sims = st.slider("Monte Carlo portfolios", 1000, 50000, 10000, 1000)
    seed = st.number_input("Random seed", 0, 10_000, 42)
    use_holdout = st.checkbox("Out-of-sample check")
    holdout = st.date_input("Hold-out starts", pd.Timestamp("2021-01-01")).isoformat() if use_holdout else None

prices = get_prices(tuple(tickers), start, upload.getvalue() if upload else None)
if prices.shape[1] < 2:
    st.error("Need at least two assets with overlapping history.")
    st.stop()
if max_w * prices.shape[1] < 1:
    st.error(f"With {prices.shape[1]} assets the cap must be at least {1 / prices.shape[1]:.0%}.")
    st.stop()

est = prices if holdout is None else prices.loc[:holdout].iloc[:-1]
mu, cov = estimate(est, shrink=shrink)

ports = {
    "Max Sharpe": max_sharpe(mu, cov, rf, max_w),
    "Min variance": min_variance(mu, cov, max_w),
    "Equal weight": pd.Series(1 / len(mu), index=mu.index),
}
pstats = {k: stats(w, mu, cov, rf) for k, w in ports.items()}
frontier = efficient_frontier(mu, cov, points=50, max_weight=max_w)
sims = monte_carlo(mu, cov, n_sims, rf, max_w, int(seed))

# ---------------------------------------------------------------- header
st.title("Portfolio Optimization Dashboard")
st.caption(f"{prices.shape[1]} assets · estimation window {est.index[0].date()} to {est.index[-1].date()} "
           f"({len(est)} days) · long-only{'' if max_w >= 1 else f', cap {max_w:.0%}'}")

c = st.columns(4)
ms, mv = pstats["Max Sharpe"], pstats["Min variance"]
c[0].metric("Max Sharpe ratio", f"{ms['sharpe']:.2f}")
c[1].metric("Max Sharpe return / vol", f"{ms['return']:.1%} / {ms['volatility']:.1%}")
c[2].metric("Min variance vol", f"{mv['volatility']:.1%}")
c[3].metric("Best random Sharpe", f"{sims['sharpe'].max():.2f}",
            help="Highest Sharpe ratio among the random portfolios; should not exceed the optimiser's.")

# ---------------------------------------------------------------- frontier chart
max_vol = max(sims["volatility"].max(), np.sqrt(np.diag(cov)).max()) * 1.05
cml = capital_market_line(rf, ms["return"], ms["volatility"], max_vol)

fig = go.Figure()
fig.add_trace(go.Scattergl(
    x=sims["volatility"], y=sims["return"], mode="markers", name="Random portfolios",
    marker=dict(size=3, color=sims["sharpe"], colorscale="Viridis", opacity=0.6,
                colorbar=dict(title="Sharpe", x=1.02)),
    hovertemplate="vol %{x:.2%}<br>ret %{y:.2%}<extra></extra>"))
fig.add_trace(go.Scatter(x=frontier["volatility"], y=frontier["return"], mode="lines",
                         name="Efficient frontier", line=dict(color="black", width=3)))
fig.add_trace(go.Scatter(x=cml["volatility"], y=cml["return"], mode="lines",
                         name="Capital Market Line", line=dict(color="#ff7f0e", dash="dash", width=2)))
vols = np.sqrt(np.diag(cov))
fig.add_trace(go.Scatter(x=vols, y=mu, mode="markers+text", text=list(mu.index), textposition="top right",
                         name="Single assets", marker=dict(symbol="x", size=9, color="grey")))
for k, s in pstats.items():
    fig.add_trace(go.Scatter(x=[s["volatility"]], y=[s["return"]], mode="markers", name=k,
                             marker=dict(symbol="star", size=18, color=COLORS[k],
                                         line=dict(color="white", width=1))))
fig.add_trace(go.Scatter(x=[0], y=[rf], mode="markers", name="Risk-free",
                         marker=dict(size=9, color="#ff7f0e")))
fig.update_layout(height=560, xaxis_title="Annual volatility", yaxis_title="Annual expected return",
                  xaxis_tickformat=".0%", yaxis_tickformat=".0%", legend=dict(orientation="h", y=-0.15),
                  margin=dict(t=30))
fig.update_xaxes(range=[0, max_vol])
st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- weights + stats
left, right = st.columns([3, 2])
with left:
    st.subheader("Weights")
    wdf = pd.DataFrame(ports)
    long = wdf.reset_index(names="asset").melt(id_vars="asset", var_name="portfolio", value_name="weight")
    wfig = px.bar(long, x="asset", y="weight", color="portfolio", barmode="group",
                  color_discrete_map=COLORS)
    wfig.update_layout(height=360, yaxis_tickformat=".0%", margin=dict(t=10), legend_title=None)
    st.plotly_chart(wfig, width="stretch")
with right:
    st.subheader("Estimated statistics")
    st.dataframe(pd.DataFrame(pstats).T.style.format({"return": "{:.2%}", "volatility": "{:.2%}",
                                                      "sharpe": "{:.2f}"}), width="stretch")
    st.subheader("Weights table")
    st.dataframe(wdf.style.format("{:.1%}"), width="stretch")

# ---------------------------------------------------------------- correlation + growth
left, right = st.columns(2)
with left:
    st.subheader("Correlation")
    corr = est.pct_change().dropna().corr()
    cfig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    cfig.update_layout(height=420, margin=dict(t=10))
    st.plotly_chart(cfig, width="stretch")
with right:
    st.subheader("Growth of $1 (weights held fixed)")
    rets = prices.pct_change().dropna()
    growth = pd.DataFrame({k: (1 + rets @ w).cumprod() for k, w in ports.items()})
    gfig = px.line(growth, color_discrete_map=COLORS)
    if holdout:
        gfig.add_vline(x=pd.Timestamp(holdout), line_dash="dot", line_color="black")
    gfig.update_layout(height=420, margin=dict(t=10), legend_title=None, yaxis_title=None, xaxis_title=None)
    st.plotly_chart(gfig, width="stretch")

# ---------------------------------------------------------------- out of sample
if holdout:
    hold = prices.loc[holdout:]
    st.subheader(f"Out of sample, {hold.index[0].date()} to {hold.index[-1].date()}")
    oos = pd.DataFrame({k: realised(hold, w, rf) for k, w in ports.items()}).T
    comp = pd.concat({"Estimated": pd.DataFrame(pstats).T, "Realised": oos}, axis=1)
    st.dataframe(comp.style.format("{:.2%}", subset=[c for c in comp.columns if c[1] != "sharpe"])
                 .format("{:.2f}", subset=[c for c in comp.columns if c[1] == "sharpe"]),
                 width="stretch")
    st.caption("A large gap between estimated and realised Sharpe ratios is estimation error at work.")

with st.expander("Monte Carlo: top 10 random portfolios by Sharpe"):
    st.dataframe(sims.nlargest(10, "sharpe").style.format("{:.3f}"), width="stretch")

st.caption("For research and education only. Not investment advice.")
