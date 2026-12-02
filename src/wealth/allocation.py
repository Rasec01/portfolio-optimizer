"""
Strategic asset allocation under the client's own constraints.

Two engines share one set of linear constraints (bounds per asset, asset-class
ranges, liquidity floor, minimum exposure to the base currency):

* CVaR (Rockafellar and Uryasev, 2000), solved as a linear programme over fat-
  tailed one-year scenarios. CVaR at 95% is the average loss in the worst 5% of
  years, which is how clients actually experience risk ("how bad is a bad year?").
* Mean-variance with the same constraints and a volatility cap, kept for comparison.

The allocation is then chosen by the client's goals rather than by a ratio: every
point on the CVaR-efficient frontier within the risk budget is run through the
lifetime Monte Carlo, and the least risky portfolio whose probability of success
is within one percentage point of the best is selected.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

from .client import Client, Suitability


@dataclass
class Constraints:
    assets: list[str]
    lower: np.ndarray
    upper: np.ndarray
    rows: list[tuple[str, np.ndarray, float, float]] = field(default_factory=list)
    max_vol: float | None = None
    cvar_limit: float | None = None
    alpha: float = 0.95

    def describe(self) -> pd.DataFrame:
        out = []
        for a, lo, hi in zip(self.assets, self.lower, self.upper):
            if hi == 0:
                out.append((f"{a}", "excluded"))
        if self.upper.max() < 1:
            out.append(("Any single asset", f"at most {self.upper[self.upper > 0].max():.0%}"))
        for label, _, lo, hi in self.rows:
            out.append((label, _range(lo, hi)))
        if self.max_vol:
            out.append(("Volatility", f"at most {self.max_vol:.0%}"))
        if self.cvar_limit:
            out.append((f"One-year CVaR ({self.alpha:.0%})", f"at most {self.cvar_limit:.0%}"))
        return pd.DataFrame(out, columns=["Constraint", "Limit"])

    def violations(self, w: np.ndarray, tol: float = 1e-6) -> list[str]:
        v = []
        if np.any(w < self.lower - tol) or np.any(w > self.upper + tol):
            v.append("asset bounds")
        if abs(w.sum() - 1) > tol:
            v.append("weights do not sum to one")
        for label, a, lo, hi in self.rows:
            x = a @ w
            if x < lo - tol or x > hi + tol:
                v.append(label)
        return v


def _range(lo, hi):
    if lo <= 0 and hi >= 1:
        return "free"
    if lo <= 0:
        return f"at most {hi:.0%}"
    if hi >= 1:
        return f"at least {lo:.0%}"
    return f"{lo:.0%} to {hi:.0%}"


def build_constraints(assets: pd.DataFrame, client: Client, suit: Suitability, hedge: pd.Series,
                      fx_today: dict | None = None, goal_window: int = 2) -> Constraints:
    names = list(assets.index)
    n = len(names)
    cons = client.constraints
    lower = np.zeros(n)
    upper = np.full(n, float(cons.get("max_asset_weight", 1.0)))
    for a in cons.get("exclude", []):
        upper[names.index(a)] = 0.0
    for a, (lo, hi) in cons.get("asset_bounds", {}).items():
        lower[names.index(a)], upper[names.index(a)] = lo, hi

    rows = []
    cls = assets["asset_class"]
    eq = (cls == "equity").to_numpy(float)
    rows.append(("Equities (risk profile)", eq, *suit.equity_range))
    for c, (lo, hi) in cons.get("asset_class_bounds", {}).items():
        rows.append((f"Asset class {c}", (cls == c).to_numpy(float), lo, hi))
    reserve = client.emergency_months / 12 * client.essential_spending
    fx_today = fx_today or {}
    near = sum(cf["amount"] * fx_today.get(cf.get("currency", client.base_currency), 1.0)
               * (min(cf.get("end_age", cf["start_age"]), client.age + goal_window - 1)
                  - max(cf["start_age"], client.age) + 1)
               for cf in client.cash_flows
               if cf["type"] == "goal" and cf["start_age"] < client.age + goal_window
               and cf.get("end_age", cf["start_age"]) >= client.age)
    floor = min((reserve + near) / client.wealth, 1.0)
    if floor > 0:
        label = f"Cash reserve ({client.emergency_months:g} months of essential spending"
        label += f" + goals due within {goal_window} years)" if near > 0 else ")"
        cash = (cls == "cash") & (assets["currency"] == client.base_currency)
        if not cash.any():   # no cash asset in the base currency: any cash will do
            cash = cls == "cash"
        rows.append((label + f", in {client.base_currency}" * bool(cash.any() and (assets.loc[cash, 'currency'] == client.base_currency).all()),
                     cash.to_numpy(float), floor, 1.0))
    # Cash is held for liquidity, not as a strategic asset: cap it at the reserve plus a margin.
    max_cash = float(cons.get("max_cash", floor + 0.10))
    if max_cash < 1:
        rows.append(("All cash", (cls == "cash").to_numpy(float), 0.0, max(max_cash, floor)))
    base = client.base_currency
    expo = np.where(assets["currency"] == base, 1.0, hedge[names].to_numpy())
    if "min_base_currency_exposure" in cons:
        rows.append((f"Exposure to {base}, after hedging", expo, float(cons["min_base_currency_exposure"]), 1.0))
    if "max_currency_exposure" in cons:
        for c, hi in cons["max_currency_exposure"].items():
            a = ((assets["currency"] == c).to_numpy(float)) * (1 - hedge[names].to_numpy())
            rows.append((f"Unhedged exposure to {c}", a, 0.0, float(hi)))
    return Constraints(names, lower, upper, rows, suit.max_vol, suit.cvar_limit)


# ---------------------------------------------------------------- CVaR linear programme
def _cvar_lp(R: np.ndarray, mu: np.ndarray, c: Constraints, *, min_return: float | None = None,
             cvar_cap: float | None = None, maximise_return: bool = False):
    """
    Variables x = [w (n), VaR level a, excess losses z (S)].
    CVaR = a + sum(z) / ((1 - alpha) S), with z_s >= -R_s w - a and z_s >= 0.
    """
    S, n = R.shape
    k = 1.0 / ((1 - c.alpha) * S)
    nv = n + 1 + S
    obj = np.zeros(nv)
    if maximise_return:
        obj[:n] = -mu
    else:
        obj[n] = 1.0
        obj[n + 1:] = k
    A_ub = [np.hstack([-R, -np.ones((S, 1)), -np.eye(S)])]
    b_ub = [np.zeros(S)]
    for _, a, lo, hi in c.rows:
        row = np.concatenate([a, np.zeros(1 + S)])
        if hi < 1 or a.max() > 1:
            A_ub.append(row[None]); b_ub.append([hi])
        if lo > 0:
            A_ub.append(-row[None]); b_ub.append([-lo])
    if min_return is not None:
        A_ub.append(np.concatenate([-mu, np.zeros(1 + S)])[None]); b_ub.append([-min_return])
    if cvar_cap is not None:
        row = np.zeros(nv); row[n] = 1.0; row[n + 1:] = k
        A_ub.append(row[None]); b_ub.append([cvar_cap])
    A_eq = np.concatenate([np.ones(n), np.zeros(1 + S)])[None]
    bounds = [(lo, hi) for lo, hi in zip(c.lower, c.upper)] + [(None, None)] + [(0, None)] * S
    res = linprog(obj, A_ub=np.vstack(A_ub), b_ub=np.concatenate(b_ub), A_eq=A_eq, b_eq=[1.0],
                  bounds=bounds, method="highs")
    if res.status != 0:
        return None
    w = np.clip(res.x[:n], 0, None)
    return w / w.sum()


def cvar(w: np.ndarray, R: np.ndarray, alpha: float = 0.95) -> float:
    """Average loss in the worst (1 - alpha) share of scenarios."""
    losses = -(R @ w)
    q = np.quantile(losses, alpha)
    return float(losses[losses >= q].mean())


def min_cvar(R, mu, c: Constraints, min_return=None):
    return _cvar_lp(R, mu, c, min_return=min_return)


def max_return_within_cvar(R, mu, c: Constraints, cap: float):
    return _cvar_lp(R, mu, c, cvar_cap=cap, maximise_return=True)


def cvar_frontier(scen: pd.DataFrame, mu: pd.Series, cov: pd.DataFrame, c: Constraints,
                  points: int = 12) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    CVaR-efficient portfolios from the least risky to the highest return the risk
    budget allows. Returns (stats, weights, notes).
    """
    R, m, S = scen[c.assets].to_numpy(), mu[c.assets].to_numpy(), cov.loc[c.assets, c.assets].to_numpy()
    notes = []
    w_lo = min_cvar(R, m, c)
    if w_lo is None:
        raise RuntimeError("The constraints cannot all be met at once; relax the client's constraints.")
    lo_cvar = cvar(w_lo, R, c.alpha)
    cap = c.cvar_limit if c.cvar_limit else np.inf
    if lo_cvar > cap:
        notes.append(f"Even the least risky portfolio allowed by the constraints has a CVaR of {lo_cvar:.1%}, "
                     f"above the {cap:.0%} limit. The constraints (for example the equity floor) conflict with "
                     "the loss tolerance; the least risky portfolio is used.")
        w_hi = w_lo
    else:
        w_hi = max_return_within_cvar(R, m, c, cap) if np.isfinite(cap) else _cvar_lp(R, m, c, maximise_return=True)
    r_lo, r_hi = float(m @ w_lo), float(m @ w_hi)
    W = []
    for r in np.linspace(r_lo, r_hi, points):
        w = w_lo if r <= r_lo + 1e-9 else min_cvar(R, m, c, min_return=r - 1e-9)
        if w is not None:
            W.append(w)
    W = np.unique(np.round(np.array(W), 6), axis=0)
    rows = []
    for w in W:
        vol = float(np.sqrt(w @ S @ w))
        rows.append({"return": float(m @ w), "volatility": vol, "cvar": cvar(w, R, c.alpha)})
    stats = pd.DataFrame(rows)
    order = stats["return"].argsort().to_numpy()
    stats = stats.iloc[order].reset_index(drop=True)
    weights = pd.DataFrame(W[order], columns=c.assets)
    if c.max_vol:
        keep = stats["volatility"] <= c.max_vol + 1e-6
        if not keep.any():
            notes.append(f"No frontier portfolio meets the {c.max_vol:.0%} volatility cap; the least volatile is kept.")
            keep.iloc[stats["volatility"].idxmin()] = True
        elif not keep.all():
            notes.append(f"{(~keep).sum()} frontier portfolios exceed the {c.max_vol:.0%} volatility cap and are dropped.")
        stats, weights = stats[keep].reset_index(drop=True), weights[keep].reset_index(drop=True)
    return stats, weights, notes


# ---------------------------------------------------------------- mean-variance with the same constraints
def mean_variance_max_sharpe(mu: pd.Series, cov: pd.DataFrame, c: Constraints, rf: float) -> pd.Series:
    m, S = mu[c.assets].to_numpy(), cov.loc[c.assets, c.assets].to_numpy()
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    for _, a, lo, hi in c.rows:
        cons.append({"type": "ineq", "fun": lambda w, a=a, hi=hi: hi - a @ w})
        cons.append({"type": "ineq", "fun": lambda w, a=a, lo=lo: a @ w - lo})
    if c.max_vol:
        cons.append({"type": "ineq", "fun": lambda w: c.max_vol ** 2 - w @ S @ w})
    x0 = np.clip(np.full(len(m), 1 / len(m)), c.lower, c.upper)
    x0 /= x0.sum()
    res = minimize(lambda w: -(w @ m - rf) / np.sqrt(w @ S @ w), x0, method="SLSQP",
                   bounds=list(zip(c.lower, c.upper)), constraints=cons, options={"ftol": 1e-12, "maxiter": 2000})
    w = np.clip(res.x, 0, None)
    return pd.Series(w / w.sum(), index=c.assets, name="mean_variance")


# ---------------------------------------------------------------- choose by goals
def choose_by_goals(stats: pd.DataFrame, success: np.ndarray, tolerance: float = 0.01) -> int:
    """Index of the least risky portfolio whose success probability is within `tolerance` of the best."""
    s = np.asarray(success)
    ok = np.where(s >= s.max() - tolerance)[0]
    return int(ok[np.argmin(stats["cvar"].to_numpy()[ok])])


def exposures(w: pd.Series, assets: pd.DataFrame, base: str, hedge: pd.Series) -> dict[str, pd.Series]:
    """Weights by asset class and by currency exposure after hedging."""
    w = w.reindex(assets.index).fillna(0.0)
    by_class = w.groupby(assets["asset_class"]).sum()
    unhedged = w * (1 - hedge.reindex(assets.index).fillna(0))
    ccy = unhedged.groupby(assets["currency"]).sum()
    ccy[base] = ccy.get(base, 0.0) + float((w - unhedged)[assets["currency"] != base].sum())
    return {"asset_class": by_class[by_class.abs() > 1e-9], "currency": ccy[ccy.abs() > 1e-9].sort_values(ascending=False)}
