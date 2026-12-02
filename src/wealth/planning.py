"""
Lifetime cash-flow plan: contributions, goals, liabilities, pension income,
retirement spending under a withdrawal strategy, and taxes by account type,
simulated year by year over thousands of market paths.

Timing: cash flows happen at the start of each year of age, then the portfolio
earns that year's return. All accounts hold the same strategic allocation and
are rebalanced annually.

Taxes (assumptions set per client, not tax advice):
* taxable account: dividends and interest are taxed each year; a share of
  unrealised gains is realised each year through rebalancing; withdrawals pay
  capital-gains tax on their gain fraction (value above cost basis);
* tax-deferred account: withdrawals are taxed as income and may be locked until
  an access age;
* tax-free account: no tax.
Withdrawals are grossed up so the client receives the net amount they need, and
are taken from accounts in the client's chosen order.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .assumptions import Assumptions, BaseModel
from .client import Client

GUARDRAIL_CEILING = 1.2   # raises stop at 120% of the planned budget, so good years are not spent in full

STRATEGIES = {
    "constant_real": "Constant real spending (the '4% rule' approach): the planned budget, raised with inflation every year.",
    "fixed_percent": "Fixed percentage: withdraw the same share of the portfolio each year (4% by default); spending follows markets.",
    "guardrails": "Guardrails (Guyton-Klinger): planned budget raised with inflation, cut 10% when the withdrawal rate rises 20% "
                  "above its starting level and raised 10% when it falls 20% below; never below essential spending, never above 120% of the plan.",
    "life_expectancy": "Life-expectancy (RMD-style): withdraw the portfolio divided by the years left in the plan.",
}


@dataclass
class Paths:
    """Simulated annual market and inflation paths in the base currency."""
    asset_returns: np.ndarray      # (P, Y, n_assets) simple returns
    inflation: np.ndarray          # (P, Y)
    fx: dict                       # ccy -> (P, Y) simple change of ccy measured in base currency
    assets: list[str]

    @property
    def shape(self):
        return self.inflation.shape

    def portfolio(self, w: pd.Series) -> np.ndarray:
        return self.asset_returns @ w.reindex(self.assets).fillna(0.0).to_numpy()


def paths_from_model(model: BaseModel, log_draws: np.ndarray) -> Paths:
    n = len(model.assets)
    fx = {c: np.expm1(log_draws[:, :, n + j]) for j, c in enumerate(model.fx)}
    return Paths(np.expm1(log_draws[:, :, :n]), np.expm1(log_draws[:, :, -1]), fx, model.assets)


def deterministic_paths(model: BaseModel, years: int, port_return: float | None = None) -> Paths:
    """One path at median values (or a constant portfolio return), for required-return calculations."""
    m = model.log_mean.to_numpy()
    n = len(model.assets)
    rets = np.broadcast_to(np.expm1(m[:n]), (1, years, n)).copy()
    if port_return is not None:
        rets[:] = port_return
    fx = {c: np.full((1, years), np.expm1(m[n + j])) for j, c in enumerate(model.fx)}
    return Paths(rets, np.full((1, years), np.expm1(m[-1])), fx, model.assets)


@dataclass
class PlanResult:
    ages: np.ndarray
    wealth_real: np.ndarray        # (P, Y+1) total real wealth at the start of each age, last = end of plan
    consumption_real: np.ndarray   # (P, Y) living spending, real, retirement years
    shortfall: np.ndarray          # (P, Y) bool: essential spending or a goal not met
    goal_funded: dict              # label -> (P,) bool
    depleted_age: np.ndarray       # (P,) age when wealth ran out, nan if never
    taxes_real: np.ndarray         # (P,) lifetime taxes, real
    gross_withdrawals_real: np.ndarray
    planned_spending: float
    essential_spending: float
    legacy_target: float
    retirement_age: int

    @property
    def success(self) -> np.ndarray:
        return ~self.shortfall.any(axis=1)

    @property
    def success_rate(self) -> float:
        return float(self.success.mean())

    @property
    def full_plan_rate(self) -> float:
        """Essentials, goals and the full planned budget every year, and the legacy target at the end."""
        ret = self.ages >= self.retirement_age
        full = (self.consumption_real[:, ret] >= self.planned_spending * (1 - 1e-9)).all(axis=1)
        return float((self.success & full & (self.wealth_real[:, -1] >= self.legacy_target)).mean())

    def summary(self) -> dict:
        ret = self.ages >= self.retirement_age
        cons = self.consumption_real[:, ret]
        terminal = self.wealth_real[:, -1]
        full = (cons >= self.planned_spending * (1 - 1e-9)).all(axis=1)
        cut = np.where(cons.size, 1 - cons.min(axis=1) / self.planned_spending, 0.0)
        return {
            "plan success": self.success_rate,
            "full budget every year": float(full.mean()),
            "legacy target met": float((terminal >= self.legacy_target).mean()),
            "median spending (real)": float(np.median(cons.mean(axis=1))) if cons.size else 0.0,
            "median deepest cut": float(np.median(np.clip(cut, 0, None))),
            "worst 10% deepest cut": float(np.quantile(np.clip(cut, 0, None), 0.9)),
            "median terminal wealth (real)": float(np.median(terminal)),
            "10th pct terminal wealth (real)": float(np.quantile(terminal, 0.10)),
            "median lifetime taxes (real)": float(np.median(self.taxes_real)),
            "lifetime taxes / gross withdrawals": float(np.median(self.taxes_real / np.maximum(self.gross_withdrawals_real, 1))),
            "run out of money": float(np.isfinite(self.depleted_age).mean()),
        }


def _schedule(item: dict, ages: np.ndarray) -> np.ndarray:
    return (ages >= item["start_age"]) & (ages <= item.get("end_age", item["start_age"]))


def simulate_plan(client: Client, a: Assumptions, paths: Paths, w: pd.Series, strategy: str | None = None,
                  fixed_rate: float = 0.04) -> PlanResult:
    strategy = strategy or client.withdrawal_strategy
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown withdrawal strategy {strategy}; choose from {list(STRATEGIES)}")
    P, Y = paths.shape
    ages = client.age + np.arange(Y)
    base = client.base_currency
    tx = client.taxes
    t_inc, t_cg = tx.get("income_tax_rate", 0.0), tx.get("capital_gains_rate", 0.0)
    t_div, rho = tx.get("income_return_tax_rate", 0.0), tx.get("realisation_rate", 0.0)
    order = tx.get("withdrawal_order", ["taxable", "tax_deferred", "tax_free"])

    r_port = paths.portfolio(w)
    y_port = float(w.reindex(a.assets.index).fillna(0) @ a.assets["yield"])
    cpi = np.concatenate([np.ones((P, 1)), np.cumprod(1 + paths.inflation, axis=1)], axis=1)
    spot = a.currencies["spot_usd"]
    fx_idx = {c: np.concatenate([np.ones((P, 1)), np.cumprod(1 + v, axis=1)], axis=1) for c, v in paths.fx.items()}

    def amount(item, t):
        c = item.get("currency", base)
        amt = float(item["amount"])
        if c == base:
            return amt * (cpi[:, t] if item.get("real", True) else 1.0)
        level = (1 + a.inflation.at[c, "mean"]) ** t if item.get("real", True) else 1.0
        return amt * level * spot[c] / spot[base] * fx_idx[c][:, t]

    acc = client.accounts
    acc_type = acc["type"].to_dict()
    T = np.full(P, acc.loc[acc["type"] == "taxable", "value"].sum())
    B = np.full(P, acc.loc[acc["type"] == "taxable", "cost_basis"].sum())
    D = np.full(P, acc.loc[acc["type"] == "tax_deferred", "value"].sum())
    F = np.full(P, acc.loc[acc["type"] == "tax_free", "value"].sum())
    d_access = float(acc.loc[acc["type"] == "tax_deferred", "access_age"].max()) if (acc["type"] == "tax_deferred").any() else 0

    planned = client.essential_spending + client.discretionary_spending
    wealth = np.zeros((P, Y + 1))
    cons = np.zeros((P, Y))
    short = np.zeros((P, Y), bool)
    goals = [cf for cf in client.cash_flows if cf["type"] == "goal"]
    goal_ok = {g["label"]: np.ones(P, bool) for g in goals}
    taxes = np.zeros(P)
    gross = np.zeros(P)
    depleted = np.full(P, np.nan)
    budget = None            # guardrails: current spending budget (nominal)
    init_rate = None
    prev_ret = np.zeros(P)

    def withdraw(need, age):
        """Take `need` (net) from the accounts in order; returns unmet need. Updates state."""
        nonlocal T, B, D, F, taxes, gross
        need = need.copy()
        for kind in order:
            if kind == "taxable":
                gf = np.where(T > 0, np.clip(1 - B / np.maximum(T, 1e-12), 0, 1), 0)
                rate = gf * t_cg
                g = np.minimum(T, need / (1 - rate))
                net = g * (1 - rate)
                B = np.where(T > 0, B * (1 - g / np.maximum(T, 1e-12)), 0)
                T = T - g
            elif kind == "tax_deferred":
                if age < d_access:
                    continue
                g = np.minimum(D, need / (1 - t_inc))
                net = g * (1 - t_inc)
                D = D - g
            elif kind == "tax_free":
                g = np.minimum(F, need)
                net = g
                F = F - g
            else:
                raise ValueError(f"Unknown account type in withdrawal order: {kind}")
            taxes += (g - net) / cpi[:, t]
            gross += g / cpi[:, t]
            need = np.maximum(need - net, 0)
        return need

    for t, age in enumerate(ages):
        wealth[:, t] = (T + D + F) / cpi[:, t]
        # 1. inflows
        income = np.zeros(P)
        for cf in client.cash_flows:
            if not _schedule(cf, np.array([age]))[0]:
                continue
            if cf["type"] == "contribution":
                amt = amount(cf, t)
                kind = acc_type.get(cf.get("account"), "taxable")
                if kind == "taxable":
                    T, B = T + amt, B + amt
                elif kind == "tax_deferred":
                    D = D + amt
                else:
                    F = F + amt
            elif cf["type"] == "income":
                income += amount(cf, t)
        retired = age >= client.retirement_age
        # 2. goals and liabilities, paid first
        mandatory = np.zeros(P)
        for g in goals:
            if _schedule(g, np.array([age]))[0]:
                amt = amount(g, t)
                mandatory += amt
        if retired:
            for li in client.liabilities:
                if age <= li["end_age"]:
                    mandatory += li["annual_payment"]
        from_income = np.minimum(income, mandatory)
        income, mandatory = income - from_income, mandatory - from_income
        unmet_m = withdraw(mandatory, age) if mandatory.any() else np.zeros(P)
        if unmet_m.any():
            for g in goals:
                if _schedule(g, np.array([age]))[0]:
                    goal_ok[g["label"]] &= unmet_m <= 1e-6
        # 3. living spending
        if retired:
            W = T + D + F          # sizing uses all wealth, even if part of it is still locked
            ess = client.essential_spending * cpi[:, t]
            if strategy == "constant_real":
                target = planned * cpi[:, t]
            elif strategy == "fixed_percent":
                target = income + fixed_rate * W
            elif strategy == "life_expectancy":
                target = income + W / (client.plan_to_age - age + 1)
            else:  # guardrails
                if budget is None:
                    budget = planned * cpi[:, t]
                    init_rate = budget / np.maximum(W, 1e-9)
                else:
                    infl = paths.inflation[:, t - 1]
                    freeze = (prev_ret < 0) & (budget / np.maximum(W, 1e-9) > init_rate)
                    budget = np.where(freeze, budget, budget * (1 + infl))
                    rate = budget / np.maximum(W, 1e-9)
                    late = client.plan_to_age - age < 15
                    budget = np.where((rate > init_rate * 1.2) & ~late, budget * 0.9, budget)
                    budget = np.where((rate < init_rate * 0.8) & (init_rate > 0), budget * 1.1, budget)
                    budget = np.clip(budget, ess, planned * cpi[:, t] * GUARDRAIL_CEILING)
                target = budget
            need = np.maximum(target - income, 0)
            surplus = np.maximum(income - target, 0)
            unmet = withdraw(need, age)
            got = target - unmet
            cons[:, t] = got / cpi[:, t]
            short[:, t] = (got < ess * (1 - 1e-9)) | (unmet_m > 1e-6)
            T, B = T + surplus, B + surplus
        else:
            short[:, t] = unmet_m > 1e-6
            T, B = T + income, B + income
        newly = np.isnan(depleted) & (T + D + F <= 1e-6) & short[:, t]
        depleted[newly] = age
        # 4. returns and taxes in the taxable account
        r = r_port[:, t]
        inc = T * y_port
        tax_inc = inc * t_div
        T1 = T * (1 + r) - tax_inc
        B = B + inc - tax_inc
        realised = rho * np.maximum(T1 - B, 0)
        tax_cg = realised * t_cg
        T = np.maximum(T1 - tax_cg, 0)
        B = np.maximum(B + realised - tax_cg, 0)
        taxes += (tax_inc + tax_cg) / cpi[:, t + 1]
        D = np.maximum(D * (1 + r), 0)
        F = np.maximum(F * (1 + r), 0)
        prev_ret = r
    wealth[:, Y] = (T + D + F) / cpi[:, Y]
    return PlanResult(ages, wealth, cons, short, goal_ok, depleted, taxes, gross, planned,
                      client.essential_spending, client.legacy_target, client.retirement_age)


def required_return(client: Client, a: Assumptions, model: BaseModel, lo: float = -0.05, hi: float = 0.25):
    """
    Constant nominal portfolio return at which the plan exactly meets the legacy
    target with constant real spending, on a path where inflation and currencies
    follow their expected values. Returns (nominal, real) or (nan, nan) if out of range.
    """
    years = client.plan_to_age - client.age + 1
    w = pd.Series(1.0 / len(model.assets), index=model.assets)

    def end_wealth(r):
        p = deterministic_paths(model, years, port_return=r)
        res = simulate_plan(client, a, p, w, "constant_real")
        return res.wealth_real[0, -1] - client.legacy_target - (1e12 if res.shortfall.any() else 0)

    if end_wealth(hi) < 0:
        return np.nan, np.nan
    if end_wealth(lo) >= 0:
        r = lo
    else:
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if end_wealth(mid) < 0 else (lo, mid)
        r = hi
    infl = float(np.expm1(model.log_mean["INF"]))
    return r, (1 + r) / (1 + infl) - 1


def cash_flow_table(client: Client, a: Assumptions, model: BaseModel) -> pd.DataFrame:
    """Expected yearly cash flows in today's money (median inflation and currency paths)."""
    years = client.plan_to_age - client.age + 1
    p = deterministic_paths(model, years)
    ages = client.age + np.arange(years)
    cpi = np.concatenate([[1.0], np.cumprod(1 + p.inflation[0])])
    spot = a.currencies["spot_usd"]
    rows = []
    for t, age in enumerate(ages):
        row = {"age": age, "contributions": 0.0, "income": 0.0, "goals": 0.0, "liabilities": 0.0, "spending": 0.0}
        for cf in client.cash_flows:
            if not _schedule(cf, np.array([age]))[0]:
                continue
            c = cf.get("currency", client.base_currency)
            amt = cf["amount"] if cf.get("real", True) else cf["amount"] / cpi[t]
            if c != client.base_currency:
                fx = spot[c] / spot[client.base_currency] * np.prod(1 + p.fx[c][0, :t])
                amt = amt * (1 + a.inflation.at[c, "mean"]) ** t * fx / cpi[t]
            key = {"contribution": "contributions", "income": "income", "goal": "goals"}[cf["type"]]
            row[key] += amt * (-1 if key == "goals" else 1)
        if age >= client.retirement_age:
            row["spending"] = -(client.essential_spending + client.discretionary_spending)
            for li in client.liabilities:
                if age <= li["end_age"]:
                    row["liabilities"] -= li["annual_payment"] / cpi[t]
        rows.append(row)
    df = pd.DataFrame(rows).set_index("age")
    df["net"] = df.sum(axis=1)
    return df
