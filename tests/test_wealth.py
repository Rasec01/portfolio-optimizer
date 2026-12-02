import copy

import numpy as np
import pandas as pd
import pytest

from src.wealth.allocation import Constraints, cvar, cvar_frontier, min_cvar
from src.wealth.assumptions import base_currency_model, load_assumptions, simple_moments, simulate
from src.wealth.attribution import base_returns, brinson
from src.wealth.blacklitterman import black_litterman
from src.wealth.client import assess, load_client
from src.wealth.planning import Paths, simulate_plan
from src.wealth.rebalance import trades

CMA = "examples/cma.yaml"
CLIENT = "examples/client_mx.yaml"


@pytest.fixture(scope="module")
def a():
    return load_assumptions(CMA)


@pytest.fixture
def client():
    return load_client(CLIENT)


# ---------------------------------------------------------------- currencies
def test_home_currency_asset_is_unchanged(a):
    m = base_currency_model(a, "MXN")
    assert m.log_mean["MXN_EQ"] == pytest.approx(np.log1p(a.assets.at["MXN_EQ", "exp_return"]))
    assert m.log_cov.at["MXN_EQ", "MXN_EQ"] == pytest.approx(a.assets.at["MXN_EQ", "vol"] ** 2)


def test_full_hedge_removes_currency_risk_and_adds_carry(a):
    m = base_currency_model(a, "MXN", {"USD_BOND": 1.0})
    r = a.currencies["rate"]
    carry = np.log1p(r["MXN"]) - np.log1p(r["USD"])
    assert m.log_mean["USD_BOND"] == pytest.approx(np.log1p(a.assets.at["USD_BOND", "exp_return"]) + carry)
    assert m.log_cov.at["USD_BOND", "USD_BOND"] == pytest.approx(a.assets.at["USD_BOND", "vol"] ** 2)


def test_unhedged_foreign_asset_carries_currency_variance(a):
    # In pesos, USD equities = USD equity return - log change of MXN vs USD.
    m = base_currency_model(a, "MXN")
    s_eq, s_fx = a.assets.at["USD_EQ", "vol"], a.currencies.at["MXN", "vol"]
    rho = a.corr.at["USD_EQ", "FX:MXN"]
    expected = s_eq ** 2 + s_fx ** 2 - 2 * rho * s_eq * s_fx
    assert m.log_cov.at["USD_EQ", "USD_EQ"] == pytest.approx(expected, rel=0.02)
    # The peso is a risk-on currency (rho > 0), so for a peso investor unhedged US equities are
    # *less* volatile than in dollars: the currency is a natural hedge.
    assert rho > 0 and m.log_cov.at["USD_EQ", "USD_EQ"] < s_eq ** 2
    # a USD-based investor in USD equities has no currency risk
    assert base_currency_model(a, "USD").log_cov.at["USD_EQ", "USD_EQ"] == pytest.approx(a.assets.at["USD_EQ", "vol"] ** 2)


def test_simulated_simple_returns_match_analytic_moments(a):
    m = base_currency_model(a, "EUR")
    mu, cov = simple_moments(*m.asset_log_moments())
    draws = np.expm1(simulate(m, 200_000, 1, tail_df=None, seed=3)[:, 0, : len(m.assets)])
    assert np.abs(draws.mean(axis=0) - mu.to_numpy()).max() < 2e-3
    assert np.abs(draws.std(axis=0) - np.sqrt(np.diag(cov))).max() < 3e-3


# ---------------------------------------------------------------- Black-Litterman
def _toy_cov():
    vol = np.array([0.15, 0.20, 0.05])
    R = np.array([[1, .7, .1], [.7, 1, .1], [.1, .1, 1]])
    idx = ["A", "B", "C"]
    return pd.DataFrame(np.outer(vol, vol) * R, index=idx, columns=idx)


def test_bl_without_views_returns_prior():
    cov = _toy_cov()
    prior = pd.Series([0.06, 0.07, 0.03], index=cov.index)
    assert np.allclose(black_litterman(cov, prior, []).posterior, prior)


def test_bl_confidence_moves_posterior_towards_view():
    cov = _toy_cov()
    prior = pd.Series([0.06, 0.07, 0.03], index=cov.index)
    view = {"weights": {"A": 1, "B": -1}, "value": 0.03}
    diffs = []
    for conf in (0.01, 0.5, 0.999999):
        post = black_litterman(cov, prior, [{**view, "confidence": conf}]).posterior
        diffs.append(post["A"] - post["B"])
    assert diffs[0] == pytest.approx(-0.01, abs=2e-3)       # barely moved from the prior's -1%
    assert diffs[0] < diffs[1] < diffs[2]
    assert diffs[2] == pytest.approx(0.03, abs=1e-4)         # near-certain view is met


# ---------------------------------------------------------------- CVaR
def test_cvar_lp_matches_empirical_cvar_and_respects_constraints():
    rng = np.random.default_rng(0)
    R = rng.multivariate_normal([0.06, 0.08, 0.03], _toy_cov().to_numpy(), size=4000)
    mu = R.mean(axis=0)
    c = Constraints(["A", "B", "C"], np.zeros(3), np.array([1, 0.5, 0.8]),
                    rows=[("equity", np.array([1.0, 1.0, 0.0]), 0.3, 0.6)])
    w = min_cvar(R, mu, c)
    assert w.sum() == pytest.approx(1)
    assert not c.violations(w, tol=1e-6)
    # the LP optimum is the best a grid of feasible portfolios can do
    best = min(cvar(np.array([x, y, 1 - x - y]), R) for x in np.linspace(0, 0.6, 61) for y in np.linspace(0, 0.5, 51)
               if 0.3 <= x + y <= 0.6 and 0 <= 1 - x - y <= 0.8)
    assert cvar(w, R) <= best + 1e-3


def test_frontier_trades_risk_for_return():
    rng = np.random.default_rng(1)
    cov = _toy_cov()
    R = pd.DataFrame(rng.multivariate_normal([0.06, 0.08, 0.03], cov.to_numpy(), size=3000), columns=cov.index)
    c = Constraints(list(cov.index), np.zeros(3), np.ones(3), cvar_limit=0.25)
    stats, W, _ = cvar_frontier(R, R.mean(), cov, c, points=8)
    assert stats["return"].is_monotonic_increasing
    assert (np.diff(stats["cvar"]) >= -1e-6).all()
    assert (stats["cvar"] <= 0.25 + 1e-3).all()


# ---------------------------------------------------------------- suitability
def test_lower_of_willingness_and_capacity_sets_the_score(client):
    s = assess(client)
    assert s.score == pytest.approx(min(s.willingness, s.capacity))
    bold = copy.deepcopy(client)
    bold.questionnaire = {k: 5 for k in client.questionnaire}
    s2 = assess(bold)
    assert s2.binding == "capacity" and any("capacity" in w for w in s2.warnings)


# ---------------------------------------------------------------- planning engine
def _flat_paths(a, years, r=0.0, infl=0.0):
    n = len(a.assets)
    fx = {c: np.zeros((1, years)) for c in a.currencies.index}
    return Paths(np.full((1, years, n), r), np.full((1, years), infl), fx, list(a.assets.index))


def _simple_client(client, **kw):
    c = copy.deepcopy(client)
    c.cash_flows, c.liabilities = [], []
    c.taxes = {"withdrawal_order": ["taxable", "tax_deferred", "tax_free"]}
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def test_cash_flow_arithmetic_with_flat_markets(a, client):
    c = _simple_client(client, age=60, retirement_age=60, plan_to_age=69, essential_spending=50_000,
                       discretionary_spending=50_000, legacy_target=0)
    c.accounts = pd.DataFrame({"type": ["taxable"], "value": [1_000_000.0], "cost_basis": [1_000_000.0],
                               "access_age": [0]}, index=["x"])
    w = pd.Series(1 / len(a.assets), index=a.assets.index)
    res = simulate_plan(c, a, _flat_paths(a, 10), w, "constant_real")
    assert res.wealth_real[0, -1] == pytest.approx(0.0, abs=1e-6)       # 10 x 100k spent exactly
    assert res.success_rate == 1.0


def test_tax_deferred_withdrawals_are_grossed_up(a, client):
    c = _simple_client(client, age=70, retirement_age=70, plan_to_age=70, essential_spending=70_000,
                       discretionary_spending=0, legacy_target=0)
    c.taxes["income_tax_rate"] = 0.30
    c.accounts = pd.DataFrame({"type": ["tax_deferred"], "value": [1_000_000.0], "cost_basis": [np.nan],
                               "access_age": [0]}, index=["p"])
    w = pd.Series(1 / len(a.assets), index=a.assets.index)
    res = simulate_plan(c, a, _flat_paths(a, 1), w, "constant_real")
    assert res.gross_withdrawals_real[0] == pytest.approx(100_000)       # 70k net needs 100k gross at 30%
    assert res.taxes_real[0] == pytest.approx(30_000)


def test_locked_account_cannot_fund_spending(a, client):
    c = _simple_client(client, age=60, retirement_age=60, plan_to_age=60, essential_spending=10_000,
                       discretionary_spending=0, legacy_target=0)
    c.accounts = pd.DataFrame({"type": ["tax_deferred"], "value": [1_000_000.0], "cost_basis": [np.nan],
                               "access_age": [65]}, index=["p"])
    w = pd.Series(1 / len(a.assets), index=a.assets.index)
    assert simulate_plan(c, a, _flat_paths(a, 1), w, "constant_real").success_rate == 0.0


def test_guardrails_never_cut_below_essential_while_money_lasts(a, client):
    c = _simple_client(client, age=65, retirement_age=65, plan_to_age=90, essential_spending=40_000,
                       discretionary_spending=40_000, legacy_target=0)
    c.accounts = pd.DataFrame({"type": ["taxable"], "value": [2_000_000.0], "cost_basis": [2_000_000.0],
                               "access_age": [0]}, index=["x"])
    rng = np.random.default_rng(5)
    n, years = len(a.assets), 26
    p = Paths(np.repeat(rng.normal(0.03, 0.15, (500, years, 1)), n, axis=2), np.full((500, years), 0.02),
              {k: np.zeros((500, years)) for k in a.currencies.index}, list(a.assets.index))
    w = pd.Series(1 / n, index=a.assets.index)
    res = simulate_plan(c, a, p, w, "guardrails")
    alive = np.isnan(res.depleted_age)
    assert (res.consumption_real[alive] >= 40_000 - 1e-6).all()
    assert (res.consumption_real <= 80_000 * 1.2 + 1e-6).all()


# ---------------------------------------------------------------- rebalancing and attribution
def test_rebalance_to_target_and_no_trade_inside_bands(a):
    target = pd.Series({"USD_EQ": 0.6, "USD_BOND": 0.4})
    cur = pd.Series({"USD_EQ": 700.0, "USD_BOND": 300.0})
    tr = trades(cur, target, a.assets, band_abs=0.05)
    assert np.allclose(tr["new weight"], target[tr.index])
    assert (tr["cost"] >= 0).all()
    still = trades(pd.Series({"USD_EQ": 620.0, "USD_BOND": 380.0}), target, a.assets, band_abs=0.05)
    assert (still["trade"] == 0).all()


def test_attribution_effects_add_up(a):
    wp = pd.Series({"USD_EQ": 0.5, "MXN_EQ": 0.2, "USD_BOND": 0.3})
    wb = pd.Series({"USD_EQ": 0.3, "DEV_EQ": 0.2, "USD_BOND": 0.4, "MXN_CASH": 0.1})
    local = pd.Series({"USD_EQ": 0.12, "MXN_EQ": 0.05, "USD_BOND": 0.04, "DEV_EQ": 0.09, "MXN_CASH": 0.07})
    hedge = pd.Series(0.0, index=a.assets.index)
    br = base_returns(local, {"USD": -0.05, "EUR": 0.02}, a.assets, "MXN", hedge, a.currencies["rate"])
    att = brinson(wp, wb, local, br, a.assets["asset_class"])
    assert att.loc["Total", "total effect"] == pytest.approx(att.attrs["portfolio return"] - att.attrs["benchmark return"])
