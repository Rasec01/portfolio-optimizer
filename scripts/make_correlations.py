"""Write examples/cma_correlations.csv from a short list of pairwise assumptions (others zero)."""
import itertools
import numpy as np
import pandas as pd
import sys; sys.path.insert(0, ".")
from src.wealth.assumptions import nearest_correlation

F = ["MXN_CASH", "MXN_BOND", "MXN_EQ", "USD_CASH", "USD_BOND", "USD_EQ", "DEV_EQ", "EM_EQ",
     "EUR_CASH", "EUR_BOND", "GOLD", "REIT", "FX:EUR", "FX:MXN", "INF:USD", "INF:EUR", "INF:MXN"]
pairs = {
    ("USD_EQ", "DEV_EQ"): .80, ("USD_EQ", "EM_EQ"): .70, ("DEV_EQ", "EM_EQ"): .72,
    ("MXN_EQ", "USD_EQ"): .60, ("MXN_EQ", "EM_EQ"): .70, ("MXN_EQ", "DEV_EQ"): .55,
    ("REIT", "USD_EQ"): .75, ("REIT", "DEV_EQ"): .70, ("REIT", "EM_EQ"): .60, ("REIT", "MXN_EQ"): .50,
    ("USD_BOND", "EUR_BOND"): .60, ("USD_BOND", "MXN_BOND"): .35, ("EUR_BOND", "MXN_BOND"): .30,
    ("USD_BOND", "USD_EQ"): .10, ("EUR_BOND", "DEV_EQ"): .05, ("MXN_BOND", "MXN_EQ"): .35,
    ("USD_BOND", "REIT"): .25, ("MXN_BOND", "EM_EQ"): .20,
    ("MXN_CASH", "MXN_BOND"): .20, ("EUR_CASH", "EUR_BOND"): .20, ("INF:EUR", "EUR_CASH"): .30, ("USD_CASH", "USD_BOND"): .20,
    ("GOLD", "USD_BOND"): .25, ("GOLD", "EUR_BOND"): .20, ("GOLD", "USD_EQ"): .05, ("GOLD", "EM_EQ"): .15,
    ("GOLD", "REIT"): .10,
    ("FX:MXN", "USD_EQ"): .40, ("FX:MXN", "EM_EQ"): .50, ("FX:MXN", "MXN_EQ"): .35, ("FX:MXN", "REIT"): .30,
    ("FX:MXN", "USD_BOND"): -.10, ("FX:MXN", "MXN_BOND"): .30,
    ("FX:EUR", "USD_EQ"): .15, ("FX:EUR", "DEV_EQ"): -.10, ("FX:EUR", "EM_EQ"): .25, ("FX:EUR", "GOLD"): .35,
    ("FX:EUR", "USD_BOND"): .20, ("FX:EUR", "FX:MXN"): .25,
    ("INF:USD", "USD_BOND"): -.30, ("INF:USD", "USD_EQ"): -.10, ("INF:USD", "GOLD"): .15, ("INF:USD", "USD_CASH"): .30,
    ("INF:EUR", "EUR_BOND"): -.30, ("INF:EUR", "DEV_EQ"): -.10,
    ("INF:MXN", "MXN_BOND"): -.30, ("INF:MXN", "MXN_CASH"): .40, ("INF:MXN", "FX:MXN"): -.30, ("INF:MXN", "MXN_EQ"): -.10,
    ("INF:USD", "INF:EUR"): .50, ("INF:USD", "INF:MXN"): .40, ("INF:EUR", "INF:MXN"): .30,
}
R = pd.DataFrame(np.eye(len(F)), index=F, columns=F)
for (a, b), v in pairs.items():
    R.loc[a, b] = R.loc[b, a] = v
vals = np.linalg.eigvalsh(R.to_numpy())
print("min eigenvalue before fix:", vals.min().round(4))
R2 = nearest_correlation(R.to_numpy()).round(3)
R2 = (R2 + R2.T) / 2
np.fill_diagonal(R2, 1.0)
pd.DataFrame(R2, index=F, columns=F).to_csv("examples/cma_correlations.csv")
print("written")
