"""Forecast metrics. Every score is computed against the persistence forecast of the
same information set, so that level-R^2 is never the only number reported."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-3


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def logistic(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))


def r2(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def scores(y, yhat, y_persist) -> dict[str, float]:
    """Level metrics, skill relative to persistence, and R^2 on the change."""
    y, yhat, yp = (np.asarray(a, float) for a in (y, yhat, y_persist))
    mse_m, mse_p = np.mean((y - yhat) ** 2), np.mean((y - yp) ** 2)
    return {
        "n": int(len(y)),
        "skill_vs_persistence": float(1 - mse_m / mse_p),
        "r2_change": r2(y - yp, yhat - yp),
        "rmse": float(np.sqrt(mse_m)),
        "mae": float(np.mean(np.abs(y - yhat))),
        "r2_level": r2(y, yhat),
    }


def scores_by(df: pd.DataFrame, pred: str, by: str) -> pd.DataFrame:
    return pd.DataFrame({k: scores(g["y"], g[pred], g["y_persist"]) for k, g in df.groupby(by)}).T
