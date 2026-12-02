"""
Monitoring and rebalancing: drift against the strategic allocation, tolerance
bands, the trades that bring the portfolio back, what they cost (trading costs
and capital-gains tax), and how the portfolio's risk compares with the target's.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .allocation import cvar


def bands(target: pd.Series, band_abs: float = 0.03, band_rel: float = 0.20) -> pd.Series:
    """Tolerance per asset: the wider of an absolute band and a band relative to the target weight."""
    return np.maximum(band_abs, band_rel * target)


def drift(current: pd.Series, target: pd.Series, band_abs: float = 0.03, band_rel: float = 0.20) -> pd.DataFrame:
    idx = target.index.union(current.index)
    cur = current.reindex(idx).fillna(0.0)
    tgt = target.reindex(idx).fillna(0.0)
    w = cur / cur.sum()
    b = bands(tgt, band_abs, band_rel)
    df = pd.DataFrame({"current": w, "target": tgt, "drift": w - tgt, "band": b})
    df["outside band"] = df["drift"].abs() > df["band"] + 1e-12
    return df[(df["current"] > 0) | (df["target"] > 0)]


def trades(current: pd.Series, target: pd.Series, assets: pd.DataFrame, *, band_abs: float = 0.03,
           band_rel: float = 0.20, method: str = "to_target", cash_flow: float = 0.0,
           taxable_share: float = 0.0, gain_fraction: float = 0.0, cg_rate: float = 0.0) -> pd.DataFrame:
    """
    Trades (in base currency) to rebalance.

    method "to_target" trades every asset back to its target once any asset is outside its band;
    "to_band" only brings breaching assets back to the edge of their band and spreads the
    difference over the others in proportion to their distance from target. A new
    contribution (cash_flow > 0) or withdrawal (< 0) is used to rebalance first.

    Tax is estimated for sales made pro rata across accounts: the taxable share of each
    sale realises the account's average gain fraction.
    """
    d = drift(current, target, band_abs, band_rel)
    total = float(current.sum()) + cash_flow
    cur = current.reindex(d.index).fillna(0.0)
    goal = d["target"] * total
    if not d["outside band"].any():
        if cash_flow == 0:
            tr = pd.Series(0.0, index=d.index)
        else:   # direct the cash flow towards the target without selling anything else
            gap = goal - cur
            side = gap.clip(lower=0) if cash_flow > 0 else (-gap).clip(lower=0)
            share = side / side.sum() if side.sum() > 0 else d["target"]
            tr = share * cash_flow
    elif method == "to_target":
        tr = goal - cur
    elif method == "to_band":
        edge = d["target"] + np.sign(d["drift"]) * d["band"]
        tr = pd.Series(0.0, index=d.index)
        breach = d["outside band"]
        tr[breach] = edge[breach] * total - cur[breach]
        rest = cash_flow - tr.sum()
        gap = (goal - cur)[~breach]
        side = gap.clip(lower=0) if rest > 0 else (-gap).clip(lower=0)
        share = side / side.sum() if side.sum() > 0 else d["target"][~breach] / d["target"][~breach].sum()
        tr[~breach] = share * rest
    else:
        raise ValueError("method must be 'to_target' or 'to_band'")
    cost_bps = assets["cost_bps"].reindex(d.index).fillna(10.0)
    out = pd.DataFrame({"current value": cur, "trade": tr, "new value": cur + tr})
    out["new weight"] = out["new value"] / out["new value"].sum()
    out["cost"] = tr.abs() * cost_bps / 2 / 1e4          # cost_bps is round trip
    out["tax"] = (-tr).clip(lower=0) * taxable_share * gain_fraction * cg_rate
    return out


def risk_exposure(w: pd.Series, mu: pd.Series, cov: pd.DataFrame, scen: pd.DataFrame,
                  assets: pd.DataFrame, base: str, hedge: pd.Series) -> dict:
    """Expected return, volatility, CVaR, equity share, base-currency share and risk contributions."""
    w = w.reindex(mu.index).fillna(0.0)
    S = cov.loc[mu.index, mu.index].to_numpy()
    x = w.to_numpy()
    var = float(x @ S @ x)
    rc = pd.Series(x * (S @ x) / var, index=mu.index)
    expo_base = float(np.where(assets.loc[mu.index, "currency"] == base, 1.0, hedge[mu.index]) @ x)
    return {
        "expected return": float(x @ mu.to_numpy()),
        "volatility": float(np.sqrt(var)),
        "CVaR 95%": cvar(x, scen[mu.index].to_numpy()),
        "equities": float(x @ (assets.loc[mu.index, "asset_class"] == "equity").to_numpy(float)),
        f"exposure to {base}": expo_base,
        "risk contribution": rc[rc.abs() > 1e-6],
    }
