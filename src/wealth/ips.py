"""Investment policy statement, rendered as Markdown from the plan."""
from __future__ import annotations

from datetime import date

import pandas as pd

from .planning import STRATEGIES


def _money(x: float, ccy: str) -> str:
    return f"{ccy} {x:,.0f}"


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.to_numpy()) + " |")
    return "\n".join(lines)


def render(plan) -> str:
    c, s, a = plan.client, plan.suitability, plan.assumptions
    ccy = c.base_currency
    req_nom, req_real = plan.required
    ex = plan.exposures()
    t = plan.target[plan.target > 0].sort_values(ascending=False)
    rb = c.rebalancing
    band_abs, band_rel = rb.get("band_abs", 0.03), rb.get("band_rel", 0.20)

    alloc = pd.DataFrame({
        "Asset": [a.assets.at[i, "name"] for i in t.index],
        "Currency": [a.assets.at[i, "currency"] + (" (hedged)" if plan.model.hedge[i] > 0 else "") for i in t.index],
        "Target": [f"{v:.0%}" for v in t],
        "Range": [f"{max(v - max(band_abs, band_rel * v), 0):.0%} to {v + max(band_abs, band_rel * v):.0%}" for v in t],
    })
    def _goal(g):
        one = g.get("end_age", g["start_age"]) == g["start_age"]
        return (f"  - {g['label']}: {g.get('currency', ccy)} {g['amount']:,.0f}"
                f"{'' if one else ' a year'}{' in today’s money' if g.get('real', True) else ''}, "
                f"{'at age ' + str(g['start_age']) if one else 'age ' + str(g['start_age']) + ' to ' + str(g['end_age'])}")
    goals = [_goal(g) for g in c.cash_flows if g["type"] == "goal"]
    income = [f"  - {g['label']}: {_money(g['amount'], g.get('currency', ccy))} a year from age {g['start_age']}"
              for g in c.cash_flows if g["type"] == "income"]
    contrib = [f"  - {g['label']}: {_money(g['amount'], g.get('currency', ccy))} a year, age {g['start_age']} to "
               f"{g['end_age']}" for g in c.cash_flows if g["type"] == "contribution"]
    liab = [f"  - {li['label']}: {_money(li['annual_payment'], ccy)} a year until age {li['end_age']}"
            f" (balance {_money(li.get('balance', 0), ccy)})" for li in c.liabilities]
    accounts = "\n".join(f"  - {i}: {r['type'].replace('_', '-')}, {_money(r['value'], ccy)}"
                         + (f", cost basis {_money(r['cost_basis'], ccy)}" if r['type'] == 'taxable' else "")
                         + (f", accessible from age {int(r['access_age'])}" if r['access_age'] else "")
                         for i, r in c.accounts.iterrows())
    tx = c.taxes
    excl = ", ".join(a.assets.at[x, "name"] for x in c.constraints.get("exclude", [])) or "none"
    hedged = ", ".join(f"{a.assets.at[k, 'name']} ({v:.0%})" for k, v in plan.model.hedge.items() if v > 0) or "none"
    ccy_lines = ", ".join(f"{k} {v:.0%}" for k, v in ex["currency"].items())
    cls_lines = ", ".join(f"{k.replace('_', ' ')} {v:.0%}" for k, v in ex["asset_class"].items())
    req_txt = (f"{req_nom:.1%} a year nominal ({req_real:.1%} real)" if pd.notna(req_nom)
               else "not reachable at any plausible return")
    succ = plan.strategies["constant_real"].full_plan_rate

    return f"""# Investment Policy Statement

**Client:** {c.name}
**Base currency:** {ccy}
**Prepared:** {date.today().isoformat()}
**Capital-market assumptions as of:** {a.as_of}

## 1. Purpose

This statement sets out the client's objectives and constraints, the strategic asset allocation chosen to meet them, and how the portfolio will be monitored and rebalanced. The client and the adviser review it each year, and again whenever the client's circumstances change.

## 2. Client circumstances

- Age {c.age}. Plans to retire at {c.retirement_age}. Plan runs to age {c.plan_to_age}.
- Investable assets: {_money(c.wealth, ccy)}
{accounts}
- Planned contributions:
{chr(10).join(contrib) or '  - none'}
- Retirement spending, in today's money: essential {_money(c.essential_spending, ccy)} a year; discretionary {_money(c.discretionary_spending, ccy)} a year
- Other income:
{chr(10).join(income) or '  - none'}
- Goals:
{chr(10).join(goals) or '  - none'}
- Liabilities:
{chr(10).join(liab) or '  - none'}
- Legacy target: {_money(c.legacy_target, ccy)} in today's money at age {c.plan_to_age}

## 3. Return objective

The plan needs a constant return of **{req_txt}** to fund all goals and leave the legacy target. This assumes expected inflation and expected currency moves.

The objective is to maximise the probability of funding the full plan without exceeding the risk limits below. With the strategic allocation in section 6, that probability is **{succ:.0%}**. It comes from {plan.settings['n_paths']:,} simulated lifetimes with fat-tailed returns, stochastic inflation and stochastic currencies.

## 4. Risk objective

- Willingness to take risk: {s.willingness:.0f}/100. Capacity to bear it: {s.capacity:.0f}/100. The lower of the two, {s.binding}, sets the risk score of {s.score:.0f}/100.
- **Risk profile: {s.profile}**: equities {s.equity_range[0]:.0%} to {s.equity_range[1]:.0%}; volatility at most {s.max_vol:.0%}; average loss in the worst 5% of years (one-year CVaR 95%) at most {s.cvar_limit:.0%}.
{chr(10).join('- ' + w for w in s.warnings)}

## 5. Constraints

- **Time horizon:** two stages. Accumulation runs for {c.years_to_retirement} years. Decumulation runs for {c.plan_to_age - c.retirement_age} years.
- **Liquidity:** a cash reserve of {c.emergency_months:g} months of essential spending, plus goals that fall due within the next two years held outside risky assets.
- **Taxes (assumptions, to be confirmed with the client's tax adviser):** income tax on tax-deferred withdrawals {tx.get('income_tax_rate', 0):.0%}; capital gains {tx.get('capital_gains_rate', 0):.0%}; dividends and interest {tx.get('income_return_tax_rate', 0):.0%}. Withdrawals are taken in this order: {', '.join(tx.get('withdrawal_order', []))}.
- **Legal and regulatory:** {c.constraints.get('legal_regulatory', 'none stated')}
- **Unique circumstances:** excluded assets: {excl}. Currency hedging: {hedged}. At least {c.constraints.get('min_base_currency_exposure', 0):.0%} exposure to {ccy}. At most {c.constraints.get('max_asset_weight', 1):.0%} in any one asset.

## 6. Strategic asset allocation

Expected returns combine a market-equilibrium prior with the adviser's views (Black-Litterman). The portfolio is the least risky point on the CVaR-efficient frontier whose probability of funding the plan is within one percentage point of the best within the risk budget.

{_md_table(alloc)}

By asset class: {cls_lines}.
By currency, after hedging: {ccy_lines}.

| Metric | Value |
|---|---|
| Expected return | {plan.risk_target['expected return']:.1%} |
| Volatility | {plan.risk_target['volatility']:.1%} |
| One-year CVaR (95%) | {plan.risk_target['CVaR 95%']:.1%} |

## 7. Withdrawal policy

{STRATEGIES[c.withdrawal_strategy]}

## 8. Monitoring and rebalancing

- An asset is rebalanced when it moves outside its range: the wider of ±{band_abs:.0%} and ±{band_rel:.0%} of its target, as shown in section 6. Method: {rb.get('method', 'to_target').replace('_', ' ')}.
- Contributions and withdrawals are used to rebalance before any sale. Sales are made in tax-deferred accounts first where possible.
- Review frequency: {rb.get('review', 'quarterly')}. The client and adviser review the full plan each year, and after any change in health, employment, family or tax residence.

## 9. Approval

Client: ____________________ &nbsp;&nbsp; Adviser: ____________________ &nbsp;&nbsp; Date: __________

*Prepared with illustrative capital-market and tax assumptions. This is not investment, tax or legal advice.*
"""
