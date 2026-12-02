"""
Client profile and suitability assessment.

Suitability follows the usual practice in private banking and the CFA curriculum:
risk tolerance has two parts, the client's *willingness* to take risk (attitude,
from the questionnaire) and *ability* or capacity (horizon, income stability, how
well-funded the goals are, liquidity). When they disagree, the lower one sets
the risk budget, and the disagreement is flagged for the adviser to discuss.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# score band upper edge -> profile
PROFILES = pd.DataFrame([
    # name,                     upper, eq_min, eq_max, max_vol, cvar95
    ("Conservative",              20,   0.00,   0.25,   0.06,    0.06),
    ("Moderately conservative",   40,   0.15,   0.40,   0.09,    0.10),
    ("Balanced",                  60,   0.30,   0.60,   0.12,    0.15),
    ("Growth",                    80,   0.50,   0.80,   0.15,    0.20),
    ("Aggressive",               101,   0.65,   0.95,   0.19,    0.27),
], columns=["profile", "upper", "equity_min", "equity_max", "max_vol", "cvar95"]).set_index("profile")

STABILITY = {"high": 100.0, "medium": 60.0, "low": 25.0}


@dataclass
class Client:
    name: str
    age: int
    retirement_age: int
    plan_to_age: int
    base_currency: str
    income_stability: str
    questionnaire: dict
    max_tolerable_loss: float | None
    accounts: pd.DataFrame          # index id: type, value, cost_basis, access_age
    holdings: pd.Series             # current value by asset, base currency
    cash_flows: list[dict]
    liabilities: list[dict]
    essential_spending: float
    discretionary_spending: float
    legacy_target: float
    emergency_months: float
    taxes: dict
    constraints: dict
    withdrawal_strategy: str
    rebalancing: dict
    review_period: dict | None
    notes: dict = field(default_factory=dict)

    @property
    def wealth(self) -> float:
        return float(self.accounts["value"].sum())

    @property
    def years_to_retirement(self) -> int:
        return max(self.retirement_age - self.age, 0)

    @property
    def horizon(self) -> int:
        return self.plan_to_age - self.age


def load_client(path: str | Path | bytes) -> Client:
    """Load a client from a YAML file path, or from the YAML file's contents as bytes."""
    cfg = yaml.safe_load(path.decode() if isinstance(path, bytes) else Path(path).read_text())
    c = cfg["client"]
    acc = pd.DataFrame(cfg["accounts"]).set_index("id")
    for col, default in (("cost_basis", np.nan), ("access_age", 0)):
        if col not in acc:
            acc[col] = default
    acc["cost_basis"] = acc["cost_basis"].fillna(acc["value"])
    acc["access_age"] = acc["access_age"].fillna(0)
    bad = set(acc["type"]) - {"taxable", "tax_deferred", "tax_free"}
    if bad:
        raise ValueError(f"Unknown account types {bad}")
    holdings = pd.Series(cfg.get("holdings", {}), dtype=float)
    if len(holdings) and abs(holdings.sum() - acc["value"].sum()) > 1e-6 * acc["value"].sum():
        raise ValueError(f"Holdings ({holdings.sum():,.0f}) do not add up to account values ({acc['value'].sum():,.0f})")
    spend = cfg["retirement_spending"]
    return Client(
        name=c["name"], age=int(c["age"]), retirement_age=int(c["retirement_age"]),
        plan_to_age=int(c["plan_to_age"]), base_currency=c["base_currency"],
        income_stability=c.get("income_stability", "medium"),
        questionnaire=cfg.get("risk_questionnaire", {}),
        max_tolerable_loss=cfg.get("max_tolerable_one_year_loss"),
        accounts=acc, holdings=holdings, cash_flows=cfg.get("cash_flows", []),
        liabilities=cfg.get("liabilities", []),
        essential_spending=float(spend["essential"]), discretionary_spending=float(spend.get("discretionary", 0)),
        legacy_target=float(cfg.get("legacy_target", 0)),
        emergency_months=float(cfg.get("liquidity", {}).get("emergency_months", 6)),
        taxes=cfg.get("taxes", {}), constraints=cfg.get("constraints", {}),
        withdrawal_strategy=cfg.get("withdrawal_strategy", "constant_real"),
        rebalancing=cfg.get("rebalancing", {}), review_period=cfg.get("review_period"),
        notes=cfg.get("notes", {}),
    )


@dataclass
class Suitability:
    willingness: float
    capacity: float
    capacity_parts: dict
    score: float
    binding: str
    profile: str
    equity_range: tuple
    max_vol: float
    cvar_limit: float
    funded_ratio: float
    warnings: list[str]

    def table(self) -> pd.DataFrame:
        rows = [("Willingness (questionnaire)", f"{self.willingness:.0f} / 100"),
                *[(f"Capacity: {k}", f"{v:.0f} / 100") for k, v in self.capacity_parts.items()],
                ("Capacity (average)", f"{self.capacity:.0f} / 100"),
                ("Risk score (lower of the two)", f"{self.score:.0f} / 100, set by {self.binding}"),
                ("Risk profile", self.profile),
                ("Equity range", f"{self.equity_range[0]:.0%} to {self.equity_range[1]:.0%}"),
                ("Maximum volatility", f"{self.max_vol:.0%}"),
                ("Maximum one-year CVaR (95%)", f"{self.cvar_limit:.0%}"),
                ("Funded ratio at a 1% real return", f"{self.funded_ratio:.2f}")]
        return pd.DataFrame(rows, columns=["Item", "Value"])


def funded_ratio(client: Client, real_rate: float = 0.01, fx_real: dict | None = None) -> float:
    """
    Present value of what the client has and will receive, over the present value
    of everything the plan must pay for, discounted at a cautious real rate.
    Foreign-currency goals are converted at today's rate supplied in fx_real
    ({ccy: base units per unit of ccy}); missing currencies count at face value.
    """
    fx_real = fx_real or {}
    ages = np.arange(client.age, client.plan_to_age + 1)
    disc = (1 + real_rate) ** -(ages - client.age)
    assets = client.wealth
    need = 0.0
    for cf in client.cash_flows:
        active = (ages >= cf["start_age"]) & (ages <= cf.get("end_age", cf["start_age"]))
        amt = cf["amount"] * fx_real.get(cf.get("currency", client.base_currency), 1.0)
        pv = float((active * disc).sum() * amt)
        if cf["type"] in ("contribution", "income"):
            assets += pv
        else:
            need += pv
    retired = ages >= client.retirement_age
    need += float((retired * disc).sum() * (client.essential_spending + client.discretionary_spending))
    for li in client.liabilities:
        active = (ages >= client.retirement_age) & (ages <= li["end_age"])
        need += float((active * disc).sum() * li["annual_payment"])  # nominal, so a slight overstatement
    need += client.legacy_target * (1 + real_rate) ** -(client.plan_to_age - client.age)
    return assets / need if need > 0 else np.inf


def assess(client: Client, fx_real: dict | None = None) -> Suitability:
    q = client.questionnaire
    willingness = 50.0 if not q else (np.mean(list(q.values())) - 1) / 4 * 100
    fr = funded_ratio(client, fx_real=fx_real)
    parts = {
        "time to retirement": min(client.years_to_retirement / 20, 1.0) * 100,
        "income stability": STABILITY.get(client.income_stability, 60.0),
        "goal funding": float(np.clip((fr - 0.6) / (1.5 - 0.6), 0, 1) * 100),
    }
    capacity = float(np.mean(list(parts.values())))
    score = min(willingness, capacity)
    binding = "willingness" if willingness <= capacity else "capacity"
    prof = PROFILES[PROFILES["upper"] > score].iloc[0]
    name = PROFILES[PROFILES["upper"] > score].index[0]
    cvar = prof["cvar95"]
    warnings = []
    if client.max_tolerable_loss is not None and client.max_tolerable_loss < cvar:
        warnings.append(f"The client's stated maximum one-year loss ({client.max_tolerable_loss:.0%}) is below the "
                        f"{name.lower()} profile's limit ({cvar:.0%}); the stated figure is used.")
        cvar = client.max_tolerable_loss
    if willingness - capacity > 20:
        warnings.append("Willingness to take risk is well above the capacity to bear it. The allocation follows "
                        "capacity; explain to the client why.")
    elif capacity - willingness > 20:
        warnings.append("The client could afford more risk than they are comfortable with. The allocation follows "
                        "their comfort; revisit after discussing the trade-off, but do not push.")
    if fr < 1.0:
        warnings.append(f"The plan is under-funded at a cautious 1% real return (funded ratio {fr:.2f}): "
                        "goals depend on taking investment risk or on changing the plan.")
    return Suitability(willingness, capacity, parts, score, binding, name,
                       (prof["equity_min"], prof["equity_max"]), prof["max_vol"], cvar, fr, warnings)
