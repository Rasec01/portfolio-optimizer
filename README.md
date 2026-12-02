# Portfolio Optimizer → Wealth-Management Workflow

This repository has two layers.

1. **A wealth-management workflow** (`wealth.py`, `src/wealth/`). It takes a client from a suitability assessment through an investment policy statement, a strategic asset allocation, monitoring and rebalancing, to a client report. It handles multi-currency portfolios, retirement probability simulations, cash-flow planning, withdrawal strategies, tax assumptions by account type and personalised investment constraints.
2. **The original mean-variance optimiser** (`main.py`, `app.py`, `src/optimize.py`). It covers Markowitz portfolios, the efficient frontier, a Monte Carlo cloud, the Capital Market Line and an out-of-sample check on market data.

The workflow is built the way an adviser works: it starts from the client, not from the optimiser. The allocation is the one that gives the client the best chance of funding their own plan within the risk they can bear, not the one with the highest Sharpe ratio.

```
Client suitability       risk willingness vs capacity, goals, liabilities, liquidity
        ↓
Investment policy        return objective, risk limits, constraints, horizon   → ips.md
        ↓
Strategic allocation     Black-Litterman returns, CVaR frontier, chosen by goal probability
        ↓
Monitoring & rebalancing drift bands, trades, trading costs and tax, risk exposure
        ↓
Client report            attribution, goal probabilities, withdrawal strategies → report.html
```

## Quick start

```bash
pip install -r requirements.txt
python wealth.py                                     # fictional client in Mexico, pesos
python wealth.py --client examples/client_es.yaml    # fictional client in Spain, euros
streamlit run app.py                                 # open "Wealth plan" in the sidebar
```

Each run writes `report.html` (the client report), `ips.md` (the investment policy statement), the strategic allocation and the rebalancing trades to `outputs/<client>/`. Sample outputs for both example clients are in [`docs/`](docs/).

## How each stage works

| Stage | What the code does | Module |
|---|---|---|
| **1. Suitability** | Willingness to take risk comes from a questionnaire. Capacity comes from time to retirement, income stability and the plan's funded ratio at a cautious 1% real return. The lower of the two sets one of five risk profiles (equity range, maximum volatility, maximum one-year CVaR). The client's stated maximum loss tightens the CVaR limit. Conflicts between willingness and capacity, and under-funding, are flagged for the adviser. | `client.py` |
| **2. Investment policy** | The required return comes from the cash-flow plan: the constant return at which every goal and the legacy target are funded. The IPS records objectives, risk limits and the constraints (horizon, liquidity, taxes, legal, unique circumstances), plus the allocation with its ranges, the withdrawal policy and the rebalancing rules. | `ips.py` |
| **3. Strategic allocation** | Capital-market assumptions are set per asset in its own currency and converted to the client's base currency in log space, with optional hedging that swaps currency risk for the interest-rate differential. Black-Litterman blends market-equilibrium returns with views. Portfolios minimise CVaR (Rockafellar-Uryasev linear programme) over fat-tailed Student-t scenarios, under the client's constraints. Every point on the frontier is run through the lifetime simulation, and the least risky portfolio within one percentage point of the best probability of funding the plan is chosen. A max-Sharpe portfolio under the same constraints is shown for comparison. | `assumptions.py`, `blacklitterman.py`, `allocation.py` |
| **Cash-flow plan and retirement simulation** | Year by year over thousands of simulated lifetimes: contributions, goals (in any currency), debts, pension income and retirement spending. Inflation and exchange rates are stochastic. Accounts are taxable, tax-deferred (with an access age) or tax-free: dividends and realised gains are taxed each year, and withdrawals are grossed up for tax and taken in the client's chosen order. | `planning.py` |
| **Withdrawal strategies** | Constant real spending, fixed percentage, guardrails (Guyton-Klinger, with an essential-spending floor and a ceiling) and life-expectancy (RMD-style), compared on the same simulated markets. | `planning.py` |
| **4. Monitoring and rebalancing** | Drift against tolerance bands (the wider of an absolute and a relative band). Trades back to target or to the band edge, with new cash used first. Trading costs and estimated capital-gains tax. Current against target risk: volatility, CVaR, equity share, base-currency exposure, risk contribution per asset. | `rebalance.py` |
| **5. Client report** | Brinson-Fachler attribution by asset class on local returns, with a separate currency effect. Probability of each goal. Withdrawal-strategy comparison. "What would change the outcome" levers: retire later, save more, spend less, drop the legacy. | `attribution.py`, `report.py` |

Everything a client would tell an adviser goes in one YAML file (see [`examples/client_mx.yaml`](examples/client_mx.yaml)): age, retirement age, questionnaire answers, accounts and their tax treatment, holdings, contributions, pension, goals in any currency, debts, essential and discretionary spending, legacy, tax rates, excluded assets, hedging policy, currency limits and rebalancing rules. Market assumptions are in [`examples/cma.yaml`](examples/cma.yaml).

## Example: Ana, 48, Mexico City, pesos (fictional)

Ana has MXN 9.3M: 6.5M in a taxable brokerage account and 2.8M in a personal pension plan locked until 65. She saves MXN 540k a year and wants to retire at 60 on MXN 780k a year (480k of it essential). She will pay her daughter's university in the US in dollars, renovate her home at 55, finish paying the mortgage at 62, and leave MXN 2M. She does not want gold.

- **Suitability:** willingness 50, capacity 58, so **Balanced**. The plan is under-funded at a 1% real return (funded ratio 0.73), so the goals depend on investment returns.
- **Required return:** 7.5% a year in pesos, 3.6% real.
- **Strategic allocation:** 50% equities, 37% bonds (foreign bonds hedged to pesos), 13% Cetes. After hedging, currency exposure is 51% MXN, 25% EUR and 23% USD. Expected return 9.2%, volatility 10.2%, one-year CVaR 9.2%. It has an **83% probability of funding the full plan**, including the legacy.

![Probability of funding the plan along the CVaR frontier](docs/frontier.png)

- **Levers:** retiring two years later raises the probability to 94%. Saving 20% more or cutting discretionary spending by 20% each raise it to 89%.
- **Withdrawal strategy:** with constant real spending, 15% of simulated lifetimes run out of money. Guardrails cut discretionary spending in bad markets and keep essentials funded in 98% of lifetimes, with a median spending cut of 5%.

![Projected wealth](docs/wealth_fan.png)

- **Monitoring:** her current portfolio has 66% in equities, above the Balanced range, and 47% of its risk comes from Mexican equities. Rebalancing trades 40% of the portfolio, for about MXN 3k in trading costs and MXN 69k in estimated capital-gains tax.
- **Review:** over the last 12 months the current portfolio beat the strategic allocation by 1.7 points. The extra equity risk paid off, and the peso's rise against the dollar cost 0.9 points. The report flags that this return came from breaking the equity limit.

The second example, Javier (38, Spain, euros, Growth profile), shows the same workflow in another base currency. It includes a goal in pesos and a cap on peso exposure.

## Modelling choices and limits

- **Capital-market assumptions are illustrative.** They are set to be plausible: currency drifts close to inflation gaps, so foreign assets get no free real return. They are not forecasts. Replace them with a house view.
- **Taxes are simplified.** Rates are inputs, not rules for any country. All accounts hold the same allocation (no asset location). Realised gains from rebalancing are a fixed share of unrealised gains.
- **The model may be wrong.** Returns are fat-tailed but independent from year to year, with no mean reversion or regime changes. Exchange rates and inflation are stochastic but stationary.
- **Black-Litterman and the equilibrium prior.** Black-Litterman with an equilibrium prior gives home-market assets with small global weights (Mexican equities here) low expected returns. A home-currency exposure floor in the client's constraints keeps the spending currency well represented.
- **Choosing by goal probability favours de-risking.** Once the probability is close to its maximum, the least risky portfolio is chosen. Extra risk that adds less than a percentage point of success is not taken.

## Mean-variance optimiser (the original module)

Mean-variance portfolio optimisation (Markowitz, 1952) for a set of ETFs or stocks: the minimum-variance portfolio, the maximum-Sharpe portfolio and the efficient frontier, with long-only weights and an optional cap per asset. A Monte Carlo cloud of random portfolios and the Capital Market Line are drawn alongside, and an interactive Streamlit dashboard puts it all on one page. With `--holdout-start`, weights are estimated on the earlier period and then held fixed through the later one, next to an equal-weight portfolio.

```bash
python main.py                                         # SPY EFA EEM AGG GLD VNQ since 2010
python main.py --max-weight 0.4 --chart outputs/frontier.png
python main.py --holdout-start 2021-01-01              # estimate before 2021, test after
```

### What it does

| Piece | Detail |
|---|---|
| Inputs | Daily prices from yfinance, or a CSV with a `Date` column and one column per asset |
| Estimates | Annualised mean returns; covariance with Ledoit-Wolf shrinkage (or the sample covariance with `--no-shrink`) |
| Portfolios | Minimum variance, maximum Sharpe, any target return; equal weight as the benchmark |
| Constraints | Weights sum to one, no short positions, optional cap per asset (`--max-weight`) |
| Solver | SciPy SLSQP |
| Monte Carlo | Random long-only portfolios drawn uniformly over the weight simplex (Dirichlet), respecting the cap (`--simulations`) |
| Capital Market Line | `rf + Sharpe × volatility`, from the risk-free rate through the maximum-Sharpe (tangency) portfolio |
| Output | Weights, in-sample statistics, optional out-of-sample statistics, frontier chart, interactive dashboard |

### Dashboard

```bash
streamlit run app.py
```

The sidebar sets the tickers (or a CSV upload), start date, risk-free rate, weight cap, shrinkage, number of Monte Carlo portfolios and an optional hold-out date. The page shows:

- the efficient frontier over a cloud of random portfolios coloured by Sharpe ratio, with the Capital Market Line, the single assets and the three portfolios marked
- headline metrics, including the best random Sharpe ratio next to the optimiser's, which it should never beat
- the weights of each portfolio as a chart and a table, and their estimated statistics
- the correlation matrix and the growth of $1 for each portfolio
- estimated versus realised statistics when a hold-out date is set

### Monte Carlo and the Capital Market Line

The random portfolios show the whole long-only opportunity set: every one of them sits on or inside the frontier, and the best of them comes close to, but never beats, the maximum-Sharpe portfolio. That makes the cloud a visual check on the optimiser.

The Capital Market Line joins the risk-free rate to the maximum-Sharpe (tangency) portfolio. Points on it mix the tangency portfolio with cash; points beyond it assume borrowing at the risk-free rate. Its slope is the maximum Sharpe ratio, so it lies on or above every attainable portfolio.

### Why shrinkage and a weight cap

Mean-variance weights are very sensitive to estimation error: small changes in expected returns swing the maximum-Sharpe portfolio into one or two assets. Shrinking the covariance and capping weights make the result steadier. Expected returns stay the weakest input, which is why the minimum-variance portfolio, which ignores them, often holds up better out of sample. The holdout option lets you check this on real data.

### Results

Six ETFs (SPY, EFA, EEM, AGG, GLD, VNQ), a 40% cap per asset and Ledoit-Wolf shrinkage. Weights are estimated on January 2010 to December 2020 and then held fixed from January 2021 to November 2026. The risk-free rate is set at 2%.

| Weights | Max Sharpe | Min variance | Equal weight |
|---|---|---|---|
| AGG (US bonds) | 40.0% | 40.0% | 16.7% |
| SPY (US equities) | 40.0% | 29.4% | 16.7% |
| GLD (gold) | 19.8% | 30.6% | 16.7% |
| VNQ (real estate) | 0.2% | 0% | 16.7% |
| EFA, EEM (other equities) | 0% | 0% | 33.3% |

| Sharpe ratio | Max Sharpe | Min variance | Equal weight |
|---|---|---|---|
| Estimated, 2010-2020 | 0.82 | 0.74 | 0.49 |
| Realised, 2021-2026 | 0.59 | 0.56 | 0.44 |
| Realised return, 2021-2026 | 7.5% | 7.2% | 7.3% |
| Realised volatility, 2021-2026 | 9.3% | 9.3% | 12.0% |

Both optimised portfolios beat equal weight out of sample, but only by taking less risk: their returns were about the same. For the two optimised portfolios, the estimated Sharpe ratios overstated what happened by about 0.2, which is estimation error showing up in practice. The 40% cap binds on bonds in both portfolios and on US equities in the max-Sharpe one, so it is doing real work. This is one five-year test period, and it includes 2022, when bonds and equities fell together.

![Efficient frontier, Monte Carlo portfolios and Capital Market Line](frontier.png)


## Tests

```bash
pytest -q
```

`tests/test_wealth.py` checks the following:
- Currency conversion: home assets unchanged; a full hedge removes currency variance and adds carry; unhedged variance matches the closed form, including the peso's natural hedge on US equities.
- Simulated moments match the analytic ones.
- Black-Litterman returns the prior without views and meets a near-certain view.
- The CVaR linear programme beats a grid search and respects every constraint, and the frontier trades risk for return.
- The suitability score is the lower of willingness and capacity.
- The cash-flow engine: exact arithmetic on flat markets, tax gross-up on tax-deferred withdrawals, locked accounts, and guardrails staying between the essential floor and the ceiling.
- Rebalancing hits target and does nothing inside bands, and attribution effects add up to the active return.

`tests/test_pipeline.py` runs the whole workflow for both example clients. It checks every constraint on the chosen allocation, that the choice is near the best probability, and that the IPS and report render.

The tests check the minimum-variance weights against the closed-form two-asset solution, that weights are long-only, sum to one and respect the cap, that the maximum-Sharpe portfolio beats every point on the frontier, and that the frontier's risk rises with its return. `tests/test_simulate.py` checks that random weights are long-only, sum to one and respect the cap, that no random portfolio beats the optimiser or undercuts the minimum variance, and that the Capital Market Line passes through the risk-free rate and the tangency portfolio and lies above every random portfolio.

An interactive three-asset version runs in the browser at [cesarglez.com](https://cesarglez.com/#optimizer).

## Project structure

```
├── wealth.py                 # wealth-management workflow: report.html + ips.md
├── main.py                   # mean-variance command line
├── app.py                    # Streamlit: mean-variance dashboard
├── pages/2_Wealth_plan.py    # Streamlit: wealth-management workflow
├── examples/
│   ├── cma.yaml              # capital-market assumptions (+ cma_correlations.csv)
│   ├── client_mx.yaml        # fictional client, pesos
│   └── client_es.yaml        # fictional client, euros
├── src/
│   ├── wealth/
│   │   ├── assumptions.py    # CMAs, currency conversion and hedging, fat-tailed scenarios
│   │   ├── client.py         # client profile, suitability (willingness vs capacity)
│   │   ├── blacklitterman.py # equilibrium prior and views
│   │   ├── allocation.py     # personalised constraints, CVaR frontier, choice by goals
│   │   ├── planning.py       # cash flows, taxes, withdrawal strategies, lifetime simulation
│   │   ├── rebalance.py      # drift, bands, trades, costs, risk exposure
│   │   ├── attribution.py    # Brinson-Fachler with currency effect
│   │   ├── ips.py            # investment policy statement
│   │   ├── report.py         # client report (HTML)
│   │   └── pipeline.py       # the five stages in one call
│   ├── data.py, optimize.py, simulate.py   # mean-variance optimiser
├── docs/                     # sample reports and charts
└── tests/
```

## Disclaimer

For research and education only. The clients are fictional and the market and tax assumptions are illustrative. Not investment, tax or legal advice.

## License

MIT
