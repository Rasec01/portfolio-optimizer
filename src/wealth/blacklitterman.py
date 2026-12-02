"""
Black-Litterman expected returns (Black and Litterman, 1992; He and Litterman, 1999).

The prior is the return the market must expect for global market weights to be
optimal for an investor with risk aversion delta:

    pi = rf + delta * Sigma @ w_market

Views are linear statements P @ mu = Q with a confidence each. Following He and
Litterman, the uncertainty of view k is proportional to its variance under the
prior: omega_k = (1 - c_k) / c_k * p_k' (tau Sigma) p_k, so confidence 1 means
"certain" and confidence near 0 leaves the prior unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BLResult:
    prior: pd.Series
    posterior: pd.Series
    posterior_cov: pd.DataFrame
    views: pd.DataFrame          # label, view value, prior-implied value, posterior-implied value


def implied_returns(cov: pd.DataFrame, w_market: pd.Series, delta: float, rf: float) -> pd.Series:
    w = w_market.reindex(cov.index).fillna(0.0)
    w = w / w.sum()
    return rf + delta * cov @ w


def black_litterman(cov: pd.DataFrame, prior: pd.Series, views: list[dict], tau: float = 0.05) -> BLResult:
    assets = list(cov.index)
    S = cov.to_numpy()
    pi = prior[assets].to_numpy()
    if not views:
        return BLResult(prior, prior.copy(), cov * (1 + tau),
                        pd.DataFrame(columns=["label", "view", "prior", "posterior"]))
    P = np.zeros((len(views), len(assets)))
    Q = np.zeros(len(views))
    conf = np.zeros(len(views))
    for k, v in enumerate(views):
        for a, wt in v["weights"].items():
            if a not in assets:
                raise ValueError(f"View '{v.get('label', k)}' refers to unknown asset {a}")
            P[k, assets.index(a)] = wt
        Q[k] = v["value"]
        conf[k] = float(np.clip(v.get("confidence", 0.5), 1e-6, 1 - 1e-9))
    tS = tau * S
    omega = np.diag((1 - conf) / conf * np.einsum("ij,jk,ik->i", P, tS, P))
    M = P @ tS @ P.T + omega
    K = tS @ P.T @ np.linalg.inv(M)
    post = pi + K @ (Q - P @ pi)
    post_cov = S + tS - K @ P @ tS
    table = pd.DataFrame({"label": [v.get("label", f"view {k + 1}") for k, v in enumerate(views)],
                          "view": Q, "prior": P @ pi, "posterior": P @ post})
    return BLResult(prior[assets], pd.Series(post, index=assets),
                    pd.DataFrame((post_cov + post_cov.T) / 2, index=assets, columns=assets), table)
