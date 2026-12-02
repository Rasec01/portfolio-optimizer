"""Client investment report: a self-contained HTML page with the five stages, charts and tables."""
from __future__ import annotations

import base64
import html
import io
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .planning import STRATEGIES

# Reference categorical palette (fixed order) and text inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 10,
    "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 2,
})


def _img(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return f'<img alt="" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def _pct(x, d=1):
    return "" if pd.isna(x) else f"{x:.{d}%}"


def _table(df: pd.DataFrame, fmt: dict | None = None, index: bool = True) -> str:
    fmt = fmt or {}
    d = df.copy()
    for col, f in fmt.items():
        if col in d:
            d[col] = d[col].map(lambda v, f=f: "" if (isinstance(v, float) and np.isnan(v)) else f(v))
    return d.to_html(index=index, escape=True, border=0, classes="t", na_rep="")


def _money(x, ccy):
    return f"{ccy} {x:,.0f}"


def _short(x):
    for div, s in ((1e9, "bn"), (1e6, "m"), (1e3, "k")):
        if abs(x) >= div:
            return f"{x / div:.1f}{s}"
    return f"{x:.0f}"


# ---------------------------------------------------------------- charts
def chart_frontier(plan):
    fr, s = plan.frontier, plan.frontier_success
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(fr["cvar"], s, color=C[0], marker="o", ms=5, label="CVaR-efficient portfolios")
    k = plan.chosen
    ax.scatter([fr.at[k, "cvar"]], [s[k]], s=140, color=C[1], zorder=3, edgecolor="white", linewidth=2,
               label="Strategic allocation")
    ax.axvline(plan.constraints.cvar_limit, color=INK2, ls=":", lw=1)
    ax.annotate(f"CVaR limit {plan.constraints.cvar_limit:.0%}", (plan.constraints.cvar_limit, s.max()),
                xytext=(-4, 0), textcoords="offset points", ha="right", va="top", color=INK2, fontsize=8)
    ax.set_xlabel("One-year CVaR 95% (average loss in the worst 5% of years)")
    ax.set_ylabel("Probability of funding the full plan")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.set_title("More risk buys less and less probability of success")
    ax.legend(loc="center right")
    return _img(fig)


def chart_weights(plan):
    a = plan.assumptions.assets
    cur = plan.client.holdings / plan.client.holdings.sum()
    df = pd.DataFrame({"Current": cur, "Strategic allocation": plan.target}).fillna(0)
    df = df[(df > 0.001).any(axis=1)].sort_values("Strategic allocation")
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(df) + 0.9))
    y = np.arange(len(df))
    h = 0.38
    ax.barh(y + h / 2 + 0.01, df["Current"], h - 0.02, color=C[0], label="Current")
    ax.barh(y - h / 2 - 0.01, df["Strategic allocation"], h - 0.02, color=C[1], label="Strategic allocation")
    ax.set_yticks(y, [a.at[i, "name"] for i in df.index])
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.grid(axis="y", visible=False)
    ax.set_title("Current holdings against the strategic allocation")
    ax.legend(loc="lower right", ncol=2)
    return _img(fig)


def chart_fan(plan, res, ccy):
    ages = np.append(res.ages, res.ages[-1] + 1)
    q = np.quantile(res.wealth_real, [0.1, 0.25, 0.5, 0.75, 0.9], axis=0)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.fill_between(ages, q[0], q[4], color=C[0], alpha=0.15, lw=0, label="10th to 90th percentile")
    ax.fill_between(ages, q[1], q[3], color=C[0], alpha=0.3, lw=0, label="25th to 75th percentile")
    ax.plot(ages, q[2], color=C[0], label="Median")
    top = float(q[3].max()) * 1.35
    ax.axvline(plan.client.retirement_age, color=INK2, ls=":", lw=1)
    ax.annotate("Retirement", (plan.client.retirement_age, top * 0.5), xytext=(-4, 0),
                textcoords="offset points", color=INK2, fontsize=8, ha="right")
    if plan.client.legacy_target:
        ax.axhline(plan.client.legacy_target, color=C[1], lw=1, ls="--", label="Legacy target")
    ax.set_xlabel("Age")
    ax.set_ylabel(f"Wealth, {ccy} in today's money")
    ax.yaxis.set_major_formatter(lambda x, _: _short(x))
    ax.set_ylim(0, top)
    ax.set_title("Projected wealth across simulated lifetimes (90th percentile runs off the top)")
    ax.legend(loc="upper left")
    return _img(fig)


def chart_spending(plan, ccy):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ret = plan.client.retirement_age
    for i, (name, res) in enumerate(plan.strategies.items()):
        m = res.ages >= ret
        ages = res.ages[m]
        cons = res.consumption_real[:, m]
        ax.plot(ages, np.median(cons, axis=0), color=C[i], label=name.replace("_", " ") + " (median)")
        ax.plot(ages, np.quantile(cons, 0.1, axis=0), color=C[i], lw=1, ls="--")
    ax.axhline(plan.client.essential_spending, color=INK2, lw=1, ls=":")
    ax.annotate("Essential spending", (plan.client.plan_to_age, plan.client.essential_spending), xytext=(0, -11),
                textcoords="offset points", color=INK2, fontsize=8, ha="right")
    ax.set_xlabel("Age")
    ax.set_ylabel(f"Spending, {ccy} in today's money")
    ax.yaxis.set_major_formatter(lambda x, _: _short(x))
    ax.set_ylim(bottom=0)
    ax.set_title("Retirement spending by withdrawal strategy (dashed: bad markets, 10th percentile)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    return _img(fig)


def chart_cashflows(plan, ccy):
    cf = plan.cash_flows.drop(columns="net")
    labels = {"contributions": "Contributions", "income": "Pension and other income", "goals": "Goals",
              "liabilities": "Mortgage and other debts", "spending": "Retirement spending"}
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    pos = np.zeros(len(cf))
    neg = np.zeros(len(cf))
    for i, col in enumerate(cf.columns):
        v = cf[col].to_numpy()
        if not np.any(v):
            continue
        bottom = np.where(v >= 0, pos, neg)
        ax.bar(cf.index, v, bottom=bottom, color=C[i], width=0.8, label=labels[col], edgecolor="white", linewidth=0.5)
        pos += np.clip(v, 0, None)
        neg += np.clip(v, None, 0)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Age")
    ax.set_ylabel(f"{ccy} a year, today's money")
    ax.yaxis.set_major_formatter(lambda x, _: _short(x))
    ax.set_title("Planned cash flows (expected inflation and currencies)")
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    return _img(fig)


def chart_drift(plan):
    d = plan.drift.sort_values("drift")
    names = [plan.assumptions.assets.at[i, "name"] for i in d.index]
    fig, ax = plt.subplots(figsize=(6.4, 0.3 * len(d) + 0.9))
    y = np.arange(len(d))
    ax.barh(y, d["band"] * 2, left=-d["band"], color=GRID, height=0.7, label="Tolerance band")
    ax.barh(y, d["drift"], color=[C[7] if b else C[0] for b in d["outside band"]], height=0.4,
            label="Drift from target")
    ax.set_yticks(y, [n + ("  (outside band)" if b else "") for n, b in zip(names, d["outside band"])])
    ax.axvline(0, color=INK2, lw=0.8)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:+.0%}")
    ax.grid(axis="y", visible=False)
    ax.set_title("Drift from the strategic allocation")
    ax.legend(loc="lower right")
    return _img(fig)


# ---------------------------------------------------------------- page
CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#191919;max-width:900px;margin:32px auto;
padding:0 20px;line-height:1.5;font-size:15px}
h1{font-size:26px;margin-bottom:0} h2{font-size:19px;margin-top:40px;border-bottom:1px solid #e6e6e6;padding-bottom:4px}
h3{font-size:15px;margin-top:22px} .sub{color:#666;margin-top:4px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}
.kpi{border:1px solid #e6e6e6;border-radius:8px;padding:12px}
.kpi b{display:block;font-size:24px} .kpi span{color:#666;font-size:12.5px}
table.t{border-collapse:collapse;font-size:13px;margin:10px 0;width:100%}
table.t th,table.t td{padding:5px 8px;border-bottom:1px solid #eee;text-align:right}
table.t th:first-child,table.t td:first-child{text-align:left} table.t thead th{color:#666;font-weight:600}
img{max-width:100%;margin:8px 0} .note{background:#f6f8fb;border-left:3px solid #257de0;padding:8px 12px;margin:10px 0}
.warn{background:#fff7ed;border-left:3px solid #f47230;padding:8px 12px;margin:10px 0}
.steps{display:flex;gap:6px;flex-wrap:wrap;margin:14px 0}.steps span{background:#f2f4f7;border-radius:6px;padding:4px 10px;font-size:13px}
footer{color:#666;font-size:12px;margin-top:40px}
@media print{body{margin:0}h2{page-break-before:auto}}
"""


def render(plan) -> str:
    c, a, s = plan.client, plan.assumptions, plan.suitability
    ccy = c.base_currency
    res = plan.plan
    summ = {k: v.summary() for k, v in plan.strategies.items()}
    full = plan.strategies["constant_real"].full_plan_rate
    names = a.assets["name"]
    e = html.escape
    req_nom, req_real = plan.required

    kpis = f"""<div class="kpis">
<div class="kpi"><b>{full:.0%}</b><span>probability of funding the full plan</span></div>
<div class="kpi"><b>{res.success_rate:.0%}</b><span>essentials and goals always met, with {e(c.withdrawal_strategy.replace('_', ' '))} withdrawals</span></div>
<div class="kpi"><b>{_pct(req_nom)}</b><span>return the plan needs ({_pct(req_real)} real)</span></div>
<div class="kpi"><b>{s.profile}</b><span>risk profile, score {s.score:.0f}/100</span></div></div>"""

    warn = "".join(f'<div class="warn">{e(w)}</div>' for w in s.warnings + plan.notes)

    # 3. allocation tables
    t = plan.target[plan.target > 0].sort_values(ascending=False)
    alloc = pd.DataFrame({"Asset": [names[i] for i in t.index],
                          "Currency": [a.assets.at[i, "currency"] + (" hedged" if plan.model.hedge[i] > 0 else "") for i in t.index],
                          "Weight": t.to_numpy(), "Expected return": plan.mu[t.index].to_numpy()})
    ex = plan.exposures()
    mv_ex = plan.exposures(plan.mean_variance)
    bl = pd.DataFrame({"Asset": names, "CMA": plan.mu_cma, "Equilibrium prior": plan.bl.prior,
                       "Black-Litterman": plan.bl.posterior})
    comp = pd.DataFrame({
        "Strategic allocation (CVaR, chosen by goals)": [plan.risk_target["expected return"], plan.risk_target["volatility"],
                                                          plan.risk_target["CVaR 95%"], plan.risk_target["equities"]],
    }, index=["Expected return", "Volatility", "CVaR 95%", "Equities"])
    from .rebalance import risk_exposure
    mvr = risk_exposure(plan.mean_variance, plan.mu, plan.bl.posterior_cov, plan.scenarios, a.assets, ccy, plan.model.hedge)
    comp["Max Sharpe, same constraints"] = [mvr["expected return"], mvr["volatility"], mvr["CVaR 95%"], mvr["equities"]]
    if plan.risk_now:
        comp["Current holdings"] = [plan.risk_now["expected return"], plan.risk_now["volatility"],
                                    plan.risk_now["CVaR 95%"], plan.risk_now["equities"]]

    # 4. strategies
    st = pd.DataFrame(summ).T
    st.index = [i.replace("_", " ").capitalize() for i in st.index]
    stv = pd.DataFrame({
        "Essentials and goals always met": st["plan success"].map(_pct0),
        "Full budget every year": st["full budget every year"].map(_pct0),
        "Legacy met": st["legacy target met"].map(_pct0),
        "Median spending": st["median spending (real)"].map(_short),
        "Deepest cut, bad markets": st["worst 10% deepest cut"].map(_pct0),
        "Median wealth at end": st["median terminal wealth (real)"].map(_short),
        "Taxes / withdrawals": st["lifetime taxes / gross withdrawals"].map(_pct0),
    })
    goals = pd.DataFrame({"Goal": list(res.goal_funded), "Probability fully funded":
                          [_pct0(v.mean()) for v in res.goal_funded.values()]})
    lev = plan.levers.copy()
    if len(lev):
        lev["probability of funding the full plan"] = lev["probability of funding the full plan"].map(_pct0)
        lev["median wealth at end (real)"] = lev["median wealth at end (real)"].map(_short)
        lev.columns = ["Change", "Probability of funding the full plan", f"Median wealth at {c.plan_to_age} (real)"]

    # 4b. monitoring
    tr = plan.trades.copy()
    tr = tr[tr["trade"].abs() > 1]
    trv = pd.DataFrame({"Asset": [names[i] for i in tr.index], "Trade": tr["trade"].map(lambda v: f"{v:+,.0f}"),
                        "New weight": tr["new weight"].map(_pct0), "Trading cost": tr["cost"].map(lambda v: f"{v:,.0f}"),
                        "Est. tax": tr["tax"].map(lambda v: f"{v:,.0f}")})
    turnover = tr["trade"].abs().sum() / 2 / c.wealth if len(tr) else 0.0
    rn, rt = plan.risk_now, plan.risk_target
    risk_tbl = pd.DataFrame({"Current": [rn.get(k) for k in ("expected return", "volatility", "CVaR 95%", "equities", f"exposure to {ccy}")],
                             "Target": [rt.get(k) for k in ("expected return", "volatility", "CVaR 95%", "equities", f"exposure to {ccy}")],
                             "Limit": ["", _pct0(s.max_vol, "≤ "), _pct0(s.cvar_limit, "≤ "),
                                       f"{s.equity_range[0]:.0%} to {s.equity_range[1]:.0%}",
                                       _pct0(c.constraints.get('min_base_currency_exposure', 0), "≥ ")]},
                            index=["Expected return", "Volatility", "CVaR 95%", "Equities", f"Exposure to {ccy}"])
    for col in ("Current", "Target"):
        risk_tbl[col] = risk_tbl[col].map(lambda v: _pct(v))
    rc = pd.DataFrame({"Current": rn.get("risk contribution", pd.Series(dtype=float)),
                       "Target": rt["risk contribution"]}).fillna(0)
    rc = rc[(rc.abs() > 0.005).any(axis=1)].sort_values("Current", ascending=False).where(lambda x: x.abs() >= 0.005, 0.0)
    rc.index = [names[i] for i in rc.index]

    # 5. attribution
    att_html = "<p>No review period supplied.</p>"
    if plan.attribution is not None:
        at = plan.attribution
        av = at[["portfolio weight", "benchmark weight", "allocation", "selection", "interaction", "currency", "total effect"]].copy()
        av.index = [str(i).replace("_", " ").capitalize() for i in av.index]
        att_html = f"""<p>{at.attrs['start']} to {at.attrs['end']}: the current portfolio returned <b>{_pct(at.attrs['portfolio return'])}</b>
in {ccy}, against <b>{_pct(at.attrs['benchmark return'])}</b> for the strategic allocation. That is a difference of
{_pct(at.attrs['portfolio return'] - at.attrs['benchmark return'])}. Currency moves contributed {_pct(at.attrs['currency effect'])} of it.
The rest came from holding more or less of each asset class (allocation) and from the mix within each class (selection).</p>
{_table(av, {k: (lambda v: _pct(v, 2)) for k in av.columns})}
{_risk_note(plan, at)}"""

    held = ", ".join(f"{e(names[i])} {w:.0%}" for i, w in t.items())
    cons_tbl = plan.constraints.describe()
    cons_tbl["Constraint"] = [names.get(x, x) for x in cons_tbl["Constraint"]]

    body = f"""
<h1>Client investment report</h1>
<p class="sub">{e(c.name)} · base currency {ccy} · prepared {date.today().isoformat()} · capital-market assumptions as of {a.as_of}</p>
<div class="steps"><span>1 Suitability</span><span>2 Investment policy</span><span>3 Strategic allocation</span><span>4 Monitoring and rebalancing</span><span>5 Review</span></div>
{kpis}
{warn}

<h2>1. Client suitability</h2>
<p>Risk tolerance has two parts: how much risk the client is willing to take, from the questionnaire, and how much
their finances can bear (capacity), from time to retirement, income stability and how well funded the goals are. The lower of the two sets the
risk budget.</p>
{_table(s.table(), index=False)}

<h2>2. Investment policy</h2>
<p>The full investment policy statement is in <code>ips.md</code>. In short: the plan needs <b>{_pct(req_nom)}</b> a year ({_pct(req_real)} real)
to fund all goals and leave {_money(c.legacy_target, ccy)} in today's money at {c.plan_to_age}. The objective is the highest probability of funding the plan
within the risk limits below.</p>
{_table(cons_tbl, index=False)}
{chart_cashflows(plan, ccy)}

<h2>3. Strategic asset allocation</h2>
<p>Expected returns start from what global market weights imply (equilibrium) and are tilted by the views in the capital-market
assumptions (Black-Litterman). Returns are in {ccy} and include currency moves, plus hedging carry on hedged assets. Portfolios are built to
minimise CVaR over {plan.settings['n_scenarios']:,} fat-tailed one-year scenarios. Each point on the frontier was run through the
lifetime simulation, and the least risky portfolio within one percentage point of the best probability was chosen.</p>
{chart_frontier(plan)}
{_table(alloc, {"Weight": _pct0, "Expected return": _pct}, index=False)}
<p>By asset class: {", ".join(f"{k.replace('_', ' ')} {v:.0%}" for k, v in ex['asset_class'].items())}.
By currency, after hedging: {", ".join(f"{k} {v:.0%}" for k, v in ex['currency'].items())}
(a max-Sharpe portfolio under the same constraints: {", ".join(f"{k} {v:.0%}" for k, v in mv_ex['currency'].items())}).</p>
{_table(comp.map(_pct))}
<h3>Expected returns in {ccy}</h3>
{_table(bl.set_index('Asset'), {k: _pct for k in ['CMA', 'Equilibrium prior', 'Black-Litterman']})}
{_table(plan.bl.views.rename(columns={'label': 'View', 'view': 'Stated', 'prior': 'Prior implies', 'posterior': 'Posterior implies'}), {k: (lambda v: _pct(v, 2)) for k in ['Stated', 'Prior implies', 'Posterior implies']}, index=False) if len(plan.bl.views) else ''}

<h2>4. Retirement plan, withdrawals and monitoring</h2>
<h3>Projected wealth</h3>
{chart_fan(plan, plan.strategies['constant_real'], ccy)}
<p>Each line is a percentile across {plan.settings['n_paths']:,} simulated lifetimes. These use fat-tailed returns, stochastic inflation and stochastic
exchange rates, with taxes by account type as set out in the policy. Withdrawals are taken from accounts in the order {', '.join(c.taxes.get('withdrawal_order', []))}.</p>
<h3>Goals</h3>
{_table(goals, index=False)}
<h3>Withdrawal strategies</h3>
<p>The allocation is the same in every row; only the way the client draws on the portfolio changes. Amounts are in {ccy}, in today's money.</p>
{_table(stv)}
{chart_spending(plan, ccy)}
<p class="note">{e(STRATEGIES[c.withdrawal_strategy])} This is the strategy in the policy. It trades a few years of lower discretionary spending in bad
markets for a much lower chance of running short of essentials.</p>
<h3>What would change the outcome</h3>
{_table(lev, index=False) if len(lev) else ''}
<h3>Drift and rebalancing</h3>
{chart_drift(plan)}
<p>Rebalancing to target means trading {turnover:.0%} of the portfolio, at an estimated trading cost of
{_money(plan.trades['cost'].sum(), ccy)} and capital-gains tax of {_money(plan.trades['tax'].sum(), ccy)}. The tax estimate assumes sales are spread across accounts.
Selling inside the tax-deferred account first, and directing new savings to underweight assets, would lower it.</p>
{_table(trv, index=False)}
<h3>Risk exposure</h3>
{_table(risk_tbl)}
<p>Share of portfolio risk contributed by each asset:</p>
{_table(rc, {"Current": _pct0, "Target": _pct0})}

<h2>5. Review of the last period</h2>
{att_html}

<footer>Strategic allocation: {held}.<br>Prepared with illustrative capital-market and tax assumptions for a fictional client.
Not investment, tax or legal advice.</footer>"""
    return f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Client investment report · {e(c.name)}</title><style>{CSS}</style></head><body>{body}</body></html>"


def _pct0(v, prefix=""):
    return "" if v is None or pd.isna(v) else f"{prefix}{v:.0%}"


def _risk_note(plan, at) -> str:
    """Put a period's out- or under-performance in the context of the risk taken."""
    rn, s = plan.risk_now, plan.suitability
    if not rn:
        return ""
    diff = at.attrs["portfolio return"] - at.attrs["benchmark return"]
    breaches = []
    if rn["CVaR 95%"] > s.cvar_limit:
        breaches.append(f"its one-year CVaR is {rn['CVaR 95%']:.0%} against a limit of {s.cvar_limit:.0%}")
    if rn["equities"] > s.equity_range[1]:
        breaches.append(f"it holds {rn['equities']:.0%} in equities against a maximum of {s.equity_range[1]:.0%}")
    if rn["volatility"] > s.max_vol:
        breaches.append(f"its volatility is {rn['volatility']:.0%} against a maximum of {s.max_vol:.0%}")
    if not breaches:
        return ""
    lead = ("The current portfolio did better this year, but it is outside the client's risk limits: "
            if diff > 0 else "The current portfolio is also outside the client's risk limits: ")
    tail = (". A strong year for risky assets rewards extra risk; the same risk costs the most in a bad year."
            if diff > 0 else ".")
    return f'<p class="note">{html.escape(lead + "; ".join(breaches) + tail)}</p>'
