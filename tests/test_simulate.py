import numpy as np
import pandas as pd
import pytest

from src.optimize import max_sharpe, min_variance, stats
from src.simulate import capital_market_line, monte_carlo, random_weights


@pytest.fixture
def market():
    assets = ["A", "B", "C", "D"]
    mu = pd.Series([0.05, 0.08, 0.11, 0.03], index=assets)
    vol = np.array([0.10, 0.15, 0.22, 0.05])
    corr = np.array([[1, .3, .2, .1], [.3, 1, .5, 0], [.2, .5, 1, -.1], [.1, 0, -.1, 1]])
    cov = pd.DataFrame(np.outer(vol, vol) * corr, index=assets, columns=assets)
    return mu, cov


def test_random_weights_long_only_sum_to_one_and_capped():
    w = random_weights(5, 3000, max_weight=0.35, seed=1)
    assert w.shape == (3000, 5)
    assert np.allclose(w.sum(axis=1), 1)
    assert (w >= 0).all() and (w <= 0.35 + 1e-12).all()


def test_random_weights_rejects_impossible_cap():
    with pytest.raises(ValueError):
        random_weights(4, 10, max_weight=0.2)


def test_no_random_portfolio_beats_the_optimiser(market):
    mu, cov = market
    rf = 0.02
    sims = monte_carlo(mu, cov, 20000, rf, seed=3)
    best = stats(max_sharpe(mu, cov, rf), mu, cov, rf)["sharpe"]
    floor = stats(min_variance(mu, cov), mu, cov)["volatility"]
    assert sims["sharpe"].max() <= best + 1e-9
    assert sims["volatility"].min() >= floor - 1e-9


def test_monte_carlo_columns_are_consistent(market):
    mu, cov = market
    sims = monte_carlo(mu, cov, 500, rf=0.01, seed=0)
    W = sims[list(mu.index)].to_numpy()
    assert np.allclose(sims["return"], W @ mu.to_numpy())
    assert np.allclose(sims["sharpe"], (sims["return"] - 0.01) / sims["volatility"])


def test_cml_passes_through_risk_free_and_tangency(market):
    mu, cov = market
    rf = 0.02
    t = stats(max_sharpe(mu, cov, rf), mu, cov, rf)
    cml = capital_market_line(rf, t["return"], t["volatility"], max_vol=0.3, points=301)
    assert cml["return"].iloc[0] == pytest.approx(rf)
    assert np.interp(t["volatility"], cml["volatility"], cml["return"]) == pytest.approx(t["return"])
    # the CML is tangent to the frontier, so it lies on or above every random portfolio
    sims = monte_carlo(mu, cov, 5000, rf, seed=2)
    line = rf + (t["return"] - rf) / t["volatility"] * sims["volatility"]
    assert (sims["return"] <= line + 1e-9).all()
