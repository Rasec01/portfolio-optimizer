"""
Capital-market assumptions (CMAs) and the multi-currency layer.

Advisers plan with forward-looking assumptions, not with the last ten years of
prices, so this module starts from a CMA file: an expected return and volatility
for each asset in its own currency, a drift and volatility for each currency
against the US dollar, inflation for each currency, and one correlation matrix
across all of these "factors".

Everything is modelled in log space, where currency conversion is additive:

    log return in base = log return in local currency
                         + (1 - hedge) * log change of local currency against base
                         + hedge * hedging carry (base short rate - local short rate)

so the base-currency mean and covariance are a linear map of the factor mean and
covariance. Simple-return moments for the optimiser follow from the lognormal
formulas, and fat-tailed scenarios are drawn from a multivariate Student t with
the same covariance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

NUMERAIRE = "USD"


@dataclass
class Assumptions:
    assets: pd.DataFrame        # index: asset; asset_class, currency, exp_return, vol, yield, liquid, market_weight, cost_bps, name
    currencies: pd.DataFrame    # index: currency; drift (log, vs USD), vol, rate
    inflation: pd.DataFrame     # index: currency; mean, vol
    corr: pd.DataFrame          # factors: assets, FX:<ccy>, INF:<ccy>
    views: list = field(default_factory=list)
    risk_aversion: float = 2.5
    tau: float = 0.05
    tail_df: float | None = 6.0
    as_of: str = ""
    note: str = ""

    @property
    def asset_names(self) -> list[str]:
        return list(self.assets.index)


def load_assumptions(path: str | Path) -> Assumptions:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    assets = pd.DataFrame(cfg["assets"]).set_index("id")
    assets["liquid"] = assets.get("liquid", False).fillna(False).astype(bool)
    assets["yield"] = assets.get("yield", 0.0)
    assets["cost_bps"] = assets.get("cost_bps", 10.0)
    assets["market_weight"] = assets.get("market_weight", 0.0)
    assets["name"] = assets.get("name", pd.Series(assets.index, index=assets.index)).fillna(pd.Series(assets.index, index=assets.index))
    currencies = pd.DataFrame(cfg["currencies"]).T
    inflation = pd.DataFrame(cfg["inflation"]).T
    corr_path = path.parent / cfg["correlations"]
    corr = pd.read_csv(corr_path, index_col=0)
    a = Assumptions(assets=assets, currencies=currencies.astype(float), inflation=inflation.astype(float),
                    corr=corr, views=cfg.get("views", []), risk_aversion=cfg.get("risk_aversion", 2.5),
                    tau=cfg.get("tau", 0.05), tail_df=cfg.get("tail_df", 6.0), as_of=str(cfg.get("as_of", "")),
                    note=cfg.get("note", ""))
    _validate(a)
    return a


def factor_names(a: Assumptions) -> list[str]:
    fx = [f"FX:{c}" for c in a.currencies.index if c != NUMERAIRE]
    inf = [f"INF:{c}" for c in a.inflation.index]
    return a.asset_names + fx + inf


def _validate(a: Assumptions) -> None:
    names = factor_names(a)
    missing = [n for n in names if n not in a.corr.index or n not in a.corr.columns]
    if missing:
        raise ValueError(f"Correlation matrix is missing factors: {missing}")
    unknown = set(a.assets["currency"]) - set(a.currencies.index)
    if unknown:
        raise ValueError(f"Assets quoted in currencies without assumptions: {unknown}")
    R = a.corr.loc[names, names].to_numpy(float)
    if not np.allclose(R, R.T, atol=1e-8) or not np.allclose(np.diag(R), 1.0):
        raise ValueError("Correlation matrix must be symmetric with ones on the diagonal")


def nearest_correlation(R: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Clip negative eigenvalues so a hand-written correlation matrix is usable."""
    vals, vecs = np.linalg.eigh((R + R.T) / 2)
    R2 = vecs @ np.diag(np.clip(vals, eps, None)) @ vecs.T
    d = np.sqrt(np.diag(R2))
    return R2 / np.outer(d, d)


@dataclass
class BaseModel:
    """Joint log-return model in the client's base currency."""
    base: str
    names: list[str]            # assets, then FX:<ccy> (vs base), then INF (base inflation)
    assets: list[str]
    fx: list[str]               # currencies other than base
    log_mean: pd.Series
    log_cov: pd.DataFrame
    hedge: pd.Series

    def asset_log_moments(self):
        a = self.assets
        return self.log_mean[a], self.log_cov.loc[a, a]

    def with_asset_means(self, mu_simple: pd.Series) -> "BaseModel":
        """Return a copy whose asset log means reproduce the given simple expected returns."""
        m = self.log_mean.copy()
        var = np.diag(self.log_cov.loc[self.assets, self.assets])
        m[self.assets] = np.log1p(mu_simple[self.assets].to_numpy()) - 0.5 * var
        return BaseModel(self.base, self.names, self.assets, self.fx, m, self.log_cov, self.hedge)


def base_currency_model(a: Assumptions, base: str, hedge: dict | None = None) -> BaseModel:
    """
    Map the factor model into the client's base currency.

    hedge: {asset: hedge ratio in [0, 1]}; hedged currency risk is replaced by the
    short-rate differential (covered interest parity).
    """
    if base not in a.currencies.index or base not in a.inflation.index:
        raise ValueError(f"No currency or inflation assumptions for base currency {base}")
    hedge = pd.Series({k: 0.0 for k in a.asset_names}) if hedge is None else \
        pd.Series({k: float(hedge.get(k, 0.0)) for k in a.asset_names})
    fnames = factor_names(a)
    k = len(fnames)
    vol = np.zeros(k)
    mean = np.zeros(k)
    idx = {n: i for i, n in enumerate(fnames)}
    for asset, row in a.assets.iterrows():
        mean[idx[asset]] = np.log1p(row["exp_return"])
        vol[idx[asset]] = row["vol"]
    for c, row in a.currencies.iterrows():
        if c != NUMERAIRE:
            mean[idx[f"FX:{c}"]] = row["drift"]
            vol[idx[f"FX:{c}"]] = row["vol"]
    for c, row in a.inflation.iterrows():
        mean[idx[f"INF:{c}"]] = np.log1p(row["mean"])
        vol[idx[f"INF:{c}"]] = row["vol"]
    R = nearest_correlation(a.corr.loc[fnames, fnames].to_numpy(float))
    C = np.outer(vol, vol) * R

    fx_ccys = [c for c in a.currencies.index if c != base]
    out = a.asset_names + [f"FX:{c}" for c in fx_ccys] + ["INF"]
    B = np.zeros((len(out), k))
    const = np.zeros(len(out))

    def fx_row(c):
        """Coefficients giving log change of currency c measured in base currency."""
        r = np.zeros(k)
        if c != NUMERAIRE:
            r[idx[f"FX:{c}"]] += 1
        if base != NUMERAIRE:
            r[idx[f"FX:{base}"]] -= 1
        return r

    rate = a.currencies["rate"]
    for i, asset in enumerate(a.asset_names):
        c = a.assets.at[asset, "currency"]
        h = hedge[asset]
        B[i, idx[asset]] = 1.0
        if c != base:
            B[i] += (1 - h) * fx_row(c)
            const[i] = h * (np.log1p(rate[base]) - np.log1p(rate[c]))
    for j, c in enumerate(fx_ccys):
        B[len(a.asset_names) + j] = fx_row(c)
    B[-1, idx[f"INF:{base}"]] = 1.0

    m = B @ mean + const
    S = B @ C @ B.T
    S = (S + S.T) / 2
    return BaseModel(base, out, a.asset_names, fx_ccys, pd.Series(m, index=out),
                     pd.DataFrame(S, index=out, columns=out), hedge)


def simple_moments(log_mean: pd.Series, log_cov: pd.DataFrame):
    """Mean and covariance of simple returns when log returns are jointly normal."""
    m, S = log_mean.to_numpy(), log_cov.to_numpy()
    mu = np.exp(m + 0.5 * np.diag(S)) - 1
    cov = np.outer(1 + mu, 1 + mu) * (np.exp(S) - 1)
    return pd.Series(mu, index=log_mean.index), pd.DataFrame(cov, index=log_cov.index, columns=log_cov.columns)


def simulate(model: BaseModel, n_paths: int, n_years: int, tail_df: float | None = 6.0,
             seed: int = 0) -> np.ndarray:
    """
    Annual log returns, shape (n_paths, n_years, len(model.names)).

    With tail_df set, draws are multivariate Student t scaled to the same covariance,
    so crashes are more frequent than under a normal model with the same volatility.
    """
    rng = np.random.default_rng(seed)
    S = model.log_cov.to_numpy()
    vals, vecs = np.linalg.eigh(S)
    L = vecs @ np.diag(np.sqrt(np.clip(vals, 0, None)))
    z = rng.standard_normal((n_paths, n_years, len(model.names))) @ L.T
    if tail_df:
        w = rng.chisquare(tail_df, size=(n_paths, n_years, 1))
        z *= np.sqrt((tail_df - 2) / w)
    return z + model.log_mean.to_numpy()


def one_year_scenarios(model: BaseModel, mu_simple: pd.Series, n: int = 5000, tail_df: float | None = 6.0,
                       seed: int = 0) -> pd.DataFrame:
    """One-year simple returns of the assets, re-centred so their mean equals mu_simple exactly."""
    draws = simulate(model, n, 1, tail_df, seed)[:, 0, : len(model.assets)]
    R = np.expm1(draws)
    R += mu_simple[model.assets].to_numpy() - R.mean(axis=0)
    return pd.DataFrame(R, columns=model.assets)
