"""
Performance attribution: Brinson-Fachler by asset class on local-currency
returns, plus a separate currency effect (in the spirit of Karnosky and Singer,
1994), so a client can see whether the result came from the allocation, from
the choice of assets within each class, or from currencies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def base_returns(local: pd.Series, fx_change: dict, assets: pd.DataFrame, base: str, hedge: pd.Series,
                 rates: pd.Series) -> pd.Series:
    """Return of each asset in the base currency: local return plus unhedged currency move plus hedging carry."""
    out = {}
    for a, r in local.items():
        c = assets.at[a, "currency"]
        if c == base:
            out[a] = r
            continue
        h = float(hedge.get(a, 0.0))
        fx = fx_change.get(c, 0.0)
        carry = (1 + rates[base]) / (1 + rates[c]) - 1
        out[a] = (1 + r) * (1 + (1 - h) * fx + h * carry) - 1
    return pd.Series(out)


def brinson(wp: pd.Series, wb: pd.Series, local: pd.Series, base_ret: pd.Series, groups: pd.Series) -> pd.DataFrame:
    """
    Rows per group: weights, local returns and the allocation, selection and
    interaction effects; a 'Currency' row and a 'Total' row. Effects add up to
    the portfolio's base-currency return minus the benchmark's.
    """
    idx = wp.index.union(wb.index)
    wp, wb = wp.reindex(idx).fillna(0.0), wb.reindex(idx).fillna(0.0)
    wp, wb = wp / wp.sum(), wb / wb.sum()
    rl, rb_ = local.reindex(idx).fillna(0.0), base_ret.reindex(idx).fillna(0.0)
    g = groups.reindex(idx)
    Rb_local = float(wb @ rl)
    rows = []
    for k in sorted(g.unique()):
        m = g == k
        Wp, Wb = wp[m].sum(), wb[m].sum()
        Rp = float(wp[m] @ rl[m] / Wp) if Wp > 0 else np.nan
        Rb = float(wb[m] @ rl[m] / Wb) if Wb > 0 else np.nan
        Rp_ = Rb if np.isnan(Rp) else Rp
        Rb_ = Rp_ if np.isnan(Rb) else Rb
        rows.append({"group": k, "portfolio weight": Wp, "benchmark weight": Wb,
                     "portfolio return (local)": Rp, "benchmark return (local)": Rb,
                     "allocation": (Wp - Wb) * (Rb_ - Rb_local),
                     "selection": Wb * (Rp_ - Rb_),
                     "interaction": (Wp - Wb) * (Rp_ - Rb_)})
    df = pd.DataFrame(rows).set_index("group")
    df["currency"] = 0.0
    Rp_tot, Rb_tot = float(wp @ rb_), float(wb @ rb_)
    currency = (Rp_tot - float(wp @ rl)) - (Rb_tot - Rb_local)
    df.loc["Currency"] = {"allocation": 0.0, "selection": 0.0, "interaction": 0.0, "currency": currency,
                          "portfolio weight": np.nan, "benchmark weight": np.nan}
    df["total effect"] = df[["allocation", "selection", "interaction", "currency"]].sum(axis=1)
    df.loc["Total"] = df.sum(numeric_only=True)
    df.loc["Total", ["portfolio return (local)", "benchmark return (local)"]] = [np.nan, np.nan]
    df.attrs.update({"portfolio return": Rp_tot, "benchmark return": Rb_tot, "currency effect": currency})
    return df
