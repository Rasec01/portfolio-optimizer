"""
The five-stage workflow in one call:

1. client suitability assessment   -> client.assess
2. investment policy statement     -> ips.render (objectives and constraints from stages 1 and 3)
3. strategic asset allocation      -> Black-Litterman + CVaR frontier + choice by goal probability
4. monitoring and rebalancing      -> drift, trades, costs, risk exposure
5. client investment report        -> attribution, goal probabilities, withdrawal strategies, levers
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .allocation import (Constraints, build_constraints, choose_by_goals, cvar_frontier, exposures,
                         mean_variance_max_sharpe)
from .assumptions import (Assumptions, BaseModel, base_currency_model, load_assumptions, one_year_scenarios,
                          simple_moments, simulate)
from .attribution import base_returns, brinson
from .blacklitterman import BLResult, black_litterman, implied_returns
from .client import Client, Suitability, assess, load_client
from .planning import (STRATEGIES, PlanResult, Paths, cash_flow_table, paths_from_model, required_return,
                       simulate_plan)
from .rebalance import drift, risk_exposure, trades


@dataclass
class WealthPlan:
    client: Client
    assumptions: Assumptions
    model: BaseModel
    fx_today: dict
    suitability: Suitability
    mu_cma: pd.Series
    cov: pd.DataFrame
    bl: BLResult
    mu: pd.Series
    scenarios: pd.DataFrame
    constraints: Constraints
    frontier: pd.DataFrame
    frontier_weights: pd.DataFrame
    frontier_success: np.ndarray
    chosen: int
    target: pd.Series
    mean_variance: pd.Series
    notes: list[str]
    required: tuple
    paths: Paths
    strategies: dict[str, PlanResult]
    cash_flows: pd.DataFrame
    levers: pd.DataFrame
    drift: pd.DataFrame
    trades: pd.DataFrame
    risk_now: dict
    risk_target: dict
    attribution: pd.DataFrame | None
    settings: dict = field(default_factory=dict)

    @property
    def plan(self) -> PlanResult:
        return self.strategies[self.client.withdrawal_strategy]

    @property
    def rf(self) -> float:
        return float(self.assumptions.currencies.at[self.client.base_currency, "rate"])

    def exposures(self, w: pd.Series | None = None) -> dict:
        return exposures(self.target if w is None else w, self.assumptions.assets, self.client.base_currency,
                         self.model.hedge)


def _weights(row: pd.Series, assets: list[str]) -> pd.Series:
    return pd.Series(row.to_numpy(), index=assets)


def build_plan(client: Client | str, assumptions: Assumptions | str, *, n_paths: int = 3000,
               n_scenarios: int = 5000, prior: str = "equilibrium", frontier_points: int = 12,
               seed: int = 42, levers: bool = True) -> WealthPlan:
    c = load_client(client) if isinstance(client, str) else client
    a = load_assumptions(assumptions) if isinstance(assumptions, str) else assumptions
    unknown = set(c.holdings.index) - set(a.assets.index)
    if unknown:
        raise ValueError(f"Holdings in assets without assumptions: {unknown}")
    notes: list[str] = []

    # 1. suitability
    model = base_currency_model(a, c.base_currency, c.constraints.get("hedge"))
    spot = a.currencies["spot_usd"]
    fx_today = {k: float(spot[k] / spot[c.base_currency]) for k in spot.index}
    suit = assess(c, fx_today)

    # 3. strategic allocation (the IPS needs its results, so it is rendered afterwards)
    mu_cma, cov = simple_moments(*model.asset_log_moments())
    rf = float(a.currencies.at[c.base_currency, "rate"])
    if prior == "equilibrium":
        pi = implied_returns(cov, a.assets["market_weight"], a.risk_aversion, rf)
    elif prior == "cma":
        pi = mu_cma
    else:
        raise ValueError("prior must be 'equilibrium' or 'cma'")
    bl = black_litterman(cov, pi, a.views, a.tau)
    mu = bl.posterior
    model = model.with_asset_means(mu)
    scen = one_year_scenarios(model, mu, n_scenarios, a.tail_df, seed)
    cons = build_constraints(a.assets, c, suit, model.hedge, fx_today)
    fr, fw, fnotes = cvar_frontier(scen, mu, bl.posterior_cov, cons, frontier_points)
    notes += fnotes

    years = c.plan_to_age - c.age + 1
    paths = paths_from_model(model, simulate(model, n_paths, years, a.tail_df, seed + 1))
    # Allocation is chosen on the probability of funding the full plan: every goal, the full budget
    # every year with constant real spending, and the legacy target;
    # the withdrawal strategy is a separate decision, compared in the report.
    success = np.array([simulate_plan(c, a, paths, _weights(fw.iloc[i], cons.assets), "constant_real").full_plan_rate
                        for i in range(len(fw))])
    k = choose_by_goals(fr, success)
    target = _weights(fw.iloc[k], cons.assets)
    target[target < 1e-4] = 0.0
    target /= target.sum()
    mv = mean_variance_max_sharpe(mu, bl.posterior_cov, cons, rf)
    req = required_return(c, a, model)
    if np.isfinite(req[0]) and fr.at[k, "return"] < req[0]:
        notes.append(f"The chosen allocation's expected return ({fr.at[k, 'return']:.1%}) is below the "
                     f"{req[0]:.1%} the plan needs: the goals need a change (spending, retirement age, savings).")

    strategies = {s: simulate_plan(c, a, paths, target, s) for s in STRATEGIES}
    cf = cash_flow_table(c, a, model)

    lever_rows = []
    if levers:
        def run(label, mutate):
            c2 = copy.deepcopy(c)
            mutate(c2)
            p = paths_from_model(model, simulate(model, n_paths, c2.plan_to_age - c2.age + 1, a.tail_df, seed + 1))
            r = simulate_plan(c2, a, p, target, "constant_real")
            lever_rows.append({"change": label, "probability of funding the full plan": r.full_plan_rate,
                               "median wealth at end (real)": float(np.median(r.wealth_real[:, -1]))})
        run("Plan as it stands", lambda x: None)
        run("Retire two years later", lambda x: (setattr(x, "retirement_age", x.retirement_age + 2),
                                                 [cf.__setitem__("end_age", cf["end_age"] + 2)
                                                  for cf in x.cash_flows if cf["type"] == "contribution"]))
        run("Save 20% more until retirement", lambda x: [cf.__setitem__("amount", cf["amount"] * 1.2)
                                                         for cf in x.cash_flows if cf["type"] == "contribution"])
        run("Discretionary spending 20% lower", lambda x: setattr(x, "discretionary_spending",
                                                                  x.discretionary_spending * 0.8))
        run("No legacy target", lambda x: setattr(x, "legacy_target", 0.0))

    # 4. monitoring
    rb = c.rebalancing
    band_abs, band_rel = rb.get("band_abs", 0.03), rb.get("band_rel", 0.20)
    d = drift(c.holdings, target, band_abs, band_rel) if len(c.holdings) else pd.DataFrame()
    taxable = c.accounts[c.accounts["type"] == "taxable"]
    tshare = float(taxable["value"].sum() / c.wealth)
    gainf = float(1 - taxable["cost_basis"].sum() / taxable["value"].sum()) if len(taxable) else 0.0
    tr = trades(c.holdings, target, a.assets, band_abs=band_abs, band_rel=band_rel,
                method=rb.get("method", "to_target"), taxable_share=tshare, gain_fraction=max(gainf, 0),
                cg_rate=c.taxes.get("capital_gains_rate", 0.0)) if len(c.holdings) else pd.DataFrame()
    risk_now = risk_exposure(c.holdings / c.holdings.sum(), mu, bl.posterior_cov, scen, a.assets,
                             c.base_currency, model.hedge) if len(c.holdings) else {}
    risk_target = risk_exposure(target, mu, bl.posterior_cov, scen, a.assets, c.base_currency, model.hedge)

    # 5. attribution over the review period, current portfolio against the strategic allocation
    att = None
    rp = c.review_period
    if rp:
        local = pd.Series(rp["local_returns"], dtype=float)
        bret = base_returns(local, rp.get("fx_change", {}), a.assets, c.base_currency, model.hedge,
                            a.currencies["rate"])
        att = brinson(pd.Series(rp["start_weights"], dtype=float), target, local, bret, a.assets["asset_class"])
        att.attrs.update({"start": str(rp["start"]), "end": str(rp["end"])})

    return WealthPlan(c, a, model, fx_today, suit, mu_cma, cov, bl, mu, scen, cons, fr, fw, success, k, target,
                      mv, notes, req, paths, strategies, cf, pd.DataFrame(lever_rows), d, tr, risk_now, risk_target,
                      att, {"n_paths": n_paths, "n_scenarios": n_scenarios, "prior": prior, "seed": seed})
