"""
Wealth-management workflow: suitability -> investment policy -> strategic allocation ->
monitoring and rebalancing -> client report.

    python wealth.py                                           # example client in pesos
    python wealth.py --client examples/client_es.yaml          # example client in euros
    python wealth.py --client my_client.yaml --cma my_cma.yaml --out outputs/my_client
    python wealth.py --paths 10000 --prior cma                 # more paths; CMA returns as the prior
"""
import argparse
from pathlib import Path

import pandas as pd

from src.wealth import ips, report
from src.wealth.pipeline import build_plan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--client", default="examples/client_mx.yaml")
    p.add_argument("--cma", default="examples/cma.yaml")
    p.add_argument("--out", default=None, help="output folder (default outputs/<client file name>)")
    p.add_argument("--paths", type=int, default=3000, help="simulated lifetimes")
    p.add_argument("--scenarios", type=int, default=5000, help="one-year scenarios for CVaR")
    p.add_argument("--prior", choices=["equilibrium", "cma"], default="equilibrium")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    out = Path(a.out or f"outputs/{Path(a.client).stem}")
    out.mkdir(parents=True, exist_ok=True)

    plan = build_plan(a.client, a.cma, n_paths=a.paths, n_scenarios=a.scenarios, prior=a.prior, seed=a.seed)
    c, s = plan.client, plan.suitability
    print(f"\n{c.name}: {s.profile} (willingness {s.willingness:.0f}, capacity {s.capacity:.0f})")
    for w in s.warnings + plan.notes:
        print("  !", w)
    print(f"Required return {plan.required[0]:.2%} nominal, {plan.required[1]:.2%} real")
    print("\nStrategic allocation:")
    print((plan.target[plan.target > 0].sort_values(ascending=False) * 100).round(1).to_string())
    print(f"\nProbability of funding the full plan: {plan.strategies['constant_real'].full_plan_rate:.1%}")
    print("\nWithdrawal strategies:")
    print(pd.DataFrame({k: v.summary() for k, v in plan.strategies.items()}).T[
        ["plan success", "full budget every year", "legacy target met", "run out of money"]].round(3).to_string())

    (out / "ips.md").write_text(ips.render(plan))
    (out / "report.html").write_text(report.render(plan))
    plan.target.rename("weight").to_csv(out / "strategic_allocation.csv")
    plan.trades.to_csv(out / "rebalancing_trades.csv")
    print(f"\nWritten to {out}/: report.html, ips.md, strategic_allocation.csv, rebalancing_trades.csv")


if __name__ == "__main__":
    main()
