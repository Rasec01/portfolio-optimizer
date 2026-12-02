"""
Wealth-management workflow as a Streamlit page:
suitability -> investment policy -> strategic allocation -> monitoring -> client report.

    streamlit run app.py      # then open "Wealth plan" in the sidebar
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.wealth import ips, report  # noqa: E402
from src.wealth.assumptions import load_assumptions  # noqa: E402
from src.wealth.client import load_client  # noqa: E402
from src.wealth.pipeline import build_plan  # noqa: E402
from src.wealth.planning import STRATEGIES  # noqa: E402

st.set_page_config(page_title="Wealth plan", layout="wide")
ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = {"Ana Torres: Mexico, pesos": "examples/client_mx.yaml",
            "Javier Fernández: Spain, euros": "examples/client_es.yaml"}
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"


@st.cache_data(show_spinner="Simulating thousands of lifetimes...")
def run(client_bytes: bytes, overrides: tuple, n_paths: int, prior: str):
    c = load_client(client_bytes)
    for k, v in overrides:
        setattr(c, k, v)
    plan = build_plan(c, load_assumptions(ROOT / "examples/cma.yaml"), n_paths=n_paths, n_scenarios=4000,
                      prior=prior)
    return plan


with st.sidebar:
    st.header("Client")
    pick = st.selectbox("Example client", list(EXAMPLES))
    up = st.file_uploader("…or a client file (YAML, same format as the examples)", type=["yaml", "yml"])
    raw = up.getvalue() if up else (ROOT / EXAMPLES[pick]).read_bytes()
    c0 = load_client(raw)
    st.caption(f"{c0.name} · age {c0.age} · {c0.base_currency} {c0.wealth:,.0f}")
    st.header("What if")
    ret_age = st.slider("Retirement age", c0.age + 1, c0.plan_to_age - 5, c0.retirement_age)
    ess = st.number_input(f"Essential spending a year ({c0.base_currency}, today's money)", 0.0,
                          value=c0.essential_spending, step=10000.0)
    disc = st.number_input("Discretionary spending a year", 0.0, value=c0.discretionary_spending, step=10000.0)
    legacy = st.number_input("Legacy target", 0.0, value=c0.legacy_target, step=100000.0)
    strat = st.selectbox("Withdrawal strategy", list(STRATEGIES), list(STRATEGIES).index(c0.withdrawal_strategy),
                         format_func=lambda s: s.replace("_", " ").capitalize())
    loss = st.slider("Largest one-year loss the client can live with", 0.05, 0.40,
                     float(c0.max_tolerable_loss or 0.2), 0.01, format="%.2f")
    st.header("Model")
    prior = st.radio("Expected returns prior", ["equilibrium", "cma"],
                     format_func=lambda s: "Market equilibrium (Black-Litterman)" if s == "equilibrium" else "CMA returns")
    n_paths = st.select_slider("Simulated lifetimes", [1000, 2000, 3000, 5000], 2000)

overrides = (("retirement_age", ret_age), ("essential_spending", ess), ("discretionary_spending", disc),
             ("legacy_target", legacy), ("withdrawal_strategy", strat), ("max_tolerable_loss", loss))
plan = run(raw, overrides, n_paths, prior)
c, s, a = plan.client, plan.suitability, plan.assumptions
ccy = c.base_currency
names = a.assets["name"]

st.title("Wealth plan")
st.caption("Client suitability → investment policy → strategic asset allocation → monitoring and rebalancing → "
           "client report. Illustrative assumptions; not investment advice.")
k = st.columns(4)
k[0].metric("Probability of funding the full plan", f"{plan.strategies['constant_real'].full_plan_rate:.0%}")
k[1].metric(f"Essentials and goals met ({strat.replace('_', ' ')})", f"{plan.plan.success_rate:.0%}")
k[2].metric("Return the plan needs", f"{plan.required[0]:.1%}" if np.isfinite(plan.required[0]) else "out of reach",
            help=f"{plan.required[1]:.1%} real" if np.isfinite(plan.required[1]) else None)
k[3].metric("Risk profile", s.profile, help=f"Willingness {s.willingness:.0f}, capacity {s.capacity:.0f}")
for w in s.warnings + plan.notes:
    st.warning(w)

t1, t2, t3, t4, t5 = st.tabs(["1 Suitability", "2 Policy", "3 Allocation", "4 Plan and monitoring", "5 Report"])

with t1:
    st.dataframe(s.table(), hide_index=True, width="stretch")

with t2:
    st.markdown(ips.render(plan))

with t3:
    fr = plan.frontier
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fr["cvar"], y=plan.frontier_success, mode="lines+markers", name="CVaR-efficient portfolios",
                             line=dict(color=BLUE), customdata=fr[["return", "volatility"]],
                             hovertemplate="CVaR %{x:.1%}<br>success %{y:.1%}<br>return %{customdata[0]:.1%}"
                                           "<br>vol %{customdata[1]:.1%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[fr.at[plan.chosen, "cvar"]], y=[plan.frontier_success[plan.chosen]], mode="markers",
                             name="Strategic allocation", marker=dict(size=16, color=ORANGE, line=dict(color="white", width=2))))
    fig.update_layout(height=380, xaxis_title="One-year CVaR 95%", yaxis_title="Probability of funding the full plan",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%", margin=dict(t=20), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    left, right = st.columns(2)
    t = plan.target[plan.target > 0].sort_values(ascending=False)
    left.dataframe(pd.DataFrame({"Asset": names[t.index], "Weight": t, "Expected return": plan.mu[t.index]})
                   .style.format({"Weight": "{:.1%}", "Expected return": "{:.1%}"}), hide_index=True, width="stretch")
    ex = plan.exposures()
    right.dataframe(pd.concat({"Asset class": ex["asset_class"], "Currency after hedging": ex["currency"]})
                    .rename("weight").to_frame().style.format("{:.0%}"), width="stretch")
    st.dataframe(pd.DataFrame({"CMA": plan.mu_cma, "Equilibrium prior": plan.bl.prior, "Black-Litterman": plan.bl.posterior})
                 .set_index(names[plan.mu.index]).style.format("{:.1%}"), width="stretch")

with t4:
    res = plan.strategies["constant_real"]
    ages = np.append(res.ages, res.ages[-1] + 1)
    q = np.quantile(res.wealth_real, [0.1, 0.25, 0.5, 0.75, 0.9], axis=0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ages, y=q[4], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ages, y=q[0], fill="tonexty", fillcolor="rgba(37,125,224,0.15)", line=dict(width=0),
                             name="10th to 90th percentile"))
    fig.add_trace(go.Scatter(x=ages, y=q[3], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ages, y=q[1], fill="tonexty", fillcolor="rgba(37,125,224,0.3)", line=dict(width=0),
                             name="25th to 75th percentile"))
    fig.add_trace(go.Scatter(x=ages, y=q[2], line=dict(color=BLUE, width=2), name="Median"))
    fig.add_vline(x=c.retirement_age, line_dash="dot")
    fig.update_layout(height=380, yaxis_title=f"Wealth, {ccy} in today's money", xaxis_title="Age",
                      yaxis_range=[0, q[3].max() * 1.35], margin=dict(t=20), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    st.subheader("Withdrawal strategies")
    st.dataframe(pd.DataFrame({k: v.summary() for k, v in plan.strategies.items()}).T, width="stretch")
    st.subheader("Goals")
    st.dataframe(pd.Series({g: v.mean() for g, v in plan.plan.goal_funded.items()}, name="probability fully funded")
                 .to_frame().style.format("{:.0%}"), width="stretch")
    st.subheader("Drift and rebalancing")
    d = plan.drift.copy()
    d.index = names[d.index]
    st.dataframe(d.style.format({"current": "{:.1%}", "target": "{:.1%}", "drift": "{:+.1%}", "band": "±{:.1%}"}),
                 width="stretch")
    tr = plan.trades[plan.trades["trade"].abs() > 1].copy()
    tr.index = names[tr.index]
    st.dataframe(tr.style.format("{:,.0f}", subset=["current value", "trade", "new value", "cost", "tax"])
                 .format("{:.1%}", subset=["new weight"]), width="stretch")

with t5:
    if plan.attribution is not None:
        st.dataframe(plan.attribution.style.format("{:.2%}", na_rep=""), width="stretch")
    st.download_button("Download client report (HTML)", report.render(plan), "client_report.html",
                       "text/html")
    st.download_button("Download investment policy statement (Markdown)", ips.render(plan), "ips.md", "text/markdown")
