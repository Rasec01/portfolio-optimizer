import numpy as np
import pytest

from src.wealth import ips, report
from src.wealth.pipeline import build_plan


@pytest.fixture(scope="module", params=["examples/client_mx.yaml", "examples/client_es.yaml"])
def plan(request):
    return build_plan(request.param, "examples/cma.yaml", n_paths=400, n_scenarios=1500, frontier_points=6,
                      levers=False)


def test_strategic_allocation_meets_every_constraint(plan):
    w = plan.target[plan.constraints.assets].to_numpy()
    assert plan.target.sum() == pytest.approx(1)
    assert not plan.constraints.violations(w, tol=1e-4)
    assert plan.risk_target["volatility"] <= plan.suitability.max_vol + 1e-3


def test_chosen_portfolio_is_on_the_frontier_and_near_best_probability(plan):
    s = plan.frontier_success
    assert s[plan.chosen] >= s.max() - 0.01


def test_every_withdrawal_strategy_runs(plan):
    for res in plan.strategies.values():
        assert 0 <= res.success_rate <= 1
        assert np.isfinite(res.wealth_real).all()


def test_documents_render(plan):
    text = ips.render(plan)
    assert "Investment Policy Statement" in text and "Strategic asset allocation" in text
    page = report.render(plan)
    for section in ("1. Client suitability", "3. Strategic asset allocation", "5. Review"):
        assert section in page
