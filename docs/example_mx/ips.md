# Investment Policy Statement

**Client:** Ana Torres (fictional)
**Base currency:** MXN
**Prepared:** 2026-12-01
**Capital-market assumptions as of:** 2026-12-01

## 1. Purpose

This statement sets out the client's objectives and constraints, the strategic asset allocation chosen to meet them, and how the portfolio will be monitored and rebalanced. The client and the adviser review it each year, and again whenever the client's circumstances change.

## 2. Client circumstances

- Age 48. Plans to retire at 60. Plan runs to age 95.
- Investable assets: MXN 9,300,000
  - brokerage: taxable, MXN 6,500,000, cost basis MXN 4,800,000
  - ppr: tax-deferred, MXN 2,800,000, accessible from age 65
- Planned contributions:
  - Savings from salary: MXN 420,000 a year, age 48 to 59
  - Voluntary pension contributions: MXN 120,000 a year, age 48 to 59
- Retirement spending, in today's money: essential MXN 480,000 a year; discretionary MXN 300,000 a year
- Other income:
  - Public pension: MXN 160,000 a year from age 65
- Goals:
  - Daughter's university (US): USD 38,000 a year in today’s money, age 53 to 56
  - Home renovation: MXN 700,000 in today’s money, at age 55
- Liabilities:
  - Mortgage: MXN 216,000 a year until age 62 (balance MXN 1,400,000)
- Legacy target: MXN 2,000,000 in today's money at age 95

## 3. Return objective

The plan needs a constant return of **7.5% a year nominal (3.6% real)** to fund all goals and leave the legacy target. This assumes expected inflation and expected currency moves.

The objective is to maximise the probability of funding the full plan without exceeding the risk limits below. With the strategic allocation in section 6, that probability is **83%**. It comes from 3,000 simulated lifetimes with fat-tailed returns, stochastic inflation and stochastic currencies.

## 4. Risk objective

- Willingness to take risk: 50/100. Capacity to bear it: 58/100. The lower of the two, willingness, sets the risk score of 50/100.
- **Risk profile: Balanced**: equities 30% to 60%; volatility at most 12%; average loss in the worst 5% of years (one-year CVaR 95%) at most 15%.
- The plan is under-funded at a cautious 1% real return (funded ratio 0.73): goals depend on taking investment risk or on changing the plan.

## 5. Constraints

- **Time horizon:** two stages. Accumulation runs for 12 years. Decumulation runs for 35 years.
- **Liquidity:** a cash reserve of 6 months of essential spending, plus goals that fall due within the next two years held outside risky assets.
- **Taxes (assumptions, to be confirmed with the client's tax adviser):** income tax on tax-deferred withdrawals 30%; capital gains 10%; dividends and interest 15%. Withdrawals are taken in this order: taxable, tax_deferred, tax_free.
- **Legal and regulatory:** Mexican tax resident. PPR withdrawals before 65 lose their tax treatment, so the plan does not touch the PPR before 65.
- **Unique circumstances:** excluded assets: Gold. Currency hedging: US aggregate bonds (100%), Euro government bonds (100%). At least 40% exposure to MXN. At most 30% in any one asset.

## 6. Strategic asset allocation

Expected returns combine a market-equilibrium prior with the adviser's views (Black-Litterman). The portfolio is the least risky point on the CVaR-efficient frontier whose probability of funding the plan is within one percentage point of the best within the risk budget.

| Asset | Currency | Target | Range |
|---|---|---|---|
| Developed ex-US equities | EUR | 25% | 20% to 31% |
| US aggregate bonds | USD (hedged) | 24% | 19% to 29% |
| US equities | USD | 21% | 17% to 25% |
| Mexican T-bills (Cetes) | MXN | 13% | 10% to 16% |
| Mexican government bonds | MXN | 9% | 6% to 12% |
| Euro government bonds | EUR (hedged) | 4% | 1% to 7% |
| Emerging-market equities | USD | 3% | 0% to 6% |
| Mexican equities | MXN | 2% | 0% to 5% |

By asset class: cash 13%, equity 50%, fixed income 37%.
By currency, after hedging: MXN 51%, EUR 25%, USD 23%.

| Metric | Value |
|---|---|
| Expected return | 9.6% |
| Volatility | 10.2% |
| One-year CVaR (95%) | 9.2% |

## 7. Withdrawal policy

Guardrails (Guyton-Klinger): planned budget raised with inflation, cut 10% when the withdrawal rate rises 20% above its starting level and raised 10% when it falls 20% below; never below essential spending, never above 120% of the plan.

## 8. Monitoring and rebalancing

- An asset is rebalanced when it moves outside its range: the wider of ±3% and ±20% of its target, as shown in section 6. Method: to target.
- Contributions and withdrawals are used to rebalance before any sale. Sales are made in tax-deferred accounts first where possible.
- Review frequency: quarterly. The client and adviser review the full plan each year, and after any change in health, employment, family or tax residence.

## 9. Approval

Client: ____________________ &nbsp;&nbsp; Adviser: ____________________ &nbsp;&nbsp; Date: __________

*Prepared with illustrative capital-market and tax assumptions. This is not investment, tax or legal advice.*
