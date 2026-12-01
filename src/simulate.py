"""
Monte Carlo view of the opportunity set, and the Capital Market Line.

Random long-only portfolios fill the area under the efficient frontier. They are
a check on the optimiser rather than a substitute for it: no random portfolio
should beat the maximum-Sharpe portfolio, and none should sit left of the frontier.
"""
import numpy as np
import pandas as pd


def random_weights(n_assets: int, n_portfolios: int, max_weight: float = 1.0,
                   seed: int = 0, batch: int = 20_000) -> np.ndarray:
    """
    Draw long-only weights that sum to one, uniformly over the simplex (Dirichlet(1,...,1)).

    With a cap per asset, draws that break it are discarded and more are drawn, so the
    sample stays uniform over the capped region.
    """
    if max_weight * n_assets < 1 - 1e-12:
        raise ValueError("max_weight is too small for the weights to sum to one")
    rng = np.random.default_rng(seed)
    kept, have = [], 0
    for _ in range(1000):
        w = rng.dirichlet(np.ones(n_assets), size=batch)
        if max_weight < 1.0:
            w = w[w.max(axis=1) <= max_weight]
        kept.append(w)
        have += len(w)
        if have >= n_portfolios:
            return np.vstack(kept)[:n_portfolios]
    raise RuntimeError("Too few random portfolios met the weight cap; raise max_weight")


def monte_carlo(mu, cov, n_portfolios: int = 5000, rf: float = 0.0,
                max_weight: float = 1.0, seed: int = 0) -> pd.DataFrame:
    """Return, volatility, Sharpe ratio and weights of random long-only portfolios."""
    m, S = np.asarray(mu), np.asarray(cov)
    W = random_weights(len(m), n_portfolios, max_weight, seed)
    ret = W @ m
    vol = np.sqrt(np.einsum("ij,jk,ik->i", W, S, W))
    out = pd.DataFrame(W, columns=list(mu.index))
    out.insert(0, "sharpe", (ret - rf) / vol)
    out.insert(0, "volatility", vol)
    out.insert(0, "return", ret)
    return out


def capital_market_line(rf: float, tangency_return: float, tangency_vol: float,
                        max_vol: float, points: int = 50) -> pd.DataFrame:
    """
    Expected return of mixing the risk-free asset with the tangency (maximum-Sharpe)
    portfolio: E[R] = rf + Sharpe * volatility. Points beyond the tangency
    portfolio's volatility assume borrowing at the risk-free rate.
    """
    slope = (tangency_return - rf) / tangency_vol
    vol = np.linspace(0.0, max_vol, points)
    return pd.DataFrame({"volatility": vol, "return": rf + slope * vol})
