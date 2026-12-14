"""Tabular baselines on the release-aware forecasting samples (Phase 4).

All learned models predict the change on the logit scale,
    dz = logit(y_{t+1}) - logit(y_v),  and  yhat = logistic(logit(y_v) + dz_hat),
so that every model starts from persistence and is scored on what it adds.

Models
  persistence   yhat = y_v (latest admissible ACS value)
  drift         persistence plus the mean training change
  ar_change     linear regression of dz on logit(y_v), the last observed change and input age
  ridge         ridge regression of dz on all tabular features (train-fit imputation + missing flags)
  lgbm_change   LightGBM on dz, all features; early stopping on the validation years; several seeds
  lgbm_level    LightGBM predicting the level y directly (the prior study's formulation, but with
                release-aware lagged inputs); shows why level-R^2 is not informative

Splits
  temporal      train t <= min(val_t) - 1, validate on val_t, test on test_t (config: evaluation)
  rolling       rolling origin: for each test year T >= evaluation.rolling_first_test, train on
                t <= T-2, early-stop on T-1, test on T; pooled over T (shows sensitivity to regime change)
  lobo          leave one borough out: train on the other boroughs for t <= max(val_t),
                test on the held-out borough in test_t (no early stopping; tree count from temporal)

    python -m src.models.baselines [--protocol primary|release]
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import logistic, logit, scores, scores_by
from src.utils.config import base_parser, config_from_args, get_path, resolve_path
from src.utils.ledger import write_json
from src.utils.logging_utils import setup_logging

TARGET_V = "rent_burden_50plus_pct_v"
NON_FEATURES = {"nta_code", "t", "cutoff", "target_vintage", "acs_vintage", "y", "y_moe", "y_persist", "dy",
                "borough", "dz"}
# The target's own value enters as logit; raw counts are kept out to limit scale effects.
DROP = {"evictions_t", "evictions_tm1"}


def feature_columns(s: pd.DataFrame) -> list[str]:
    return [c for c in s.columns if c not in NON_FEATURES | DROP and pd.api.types.is_numeric_dtype(s[c])]


def prepare(s: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    s["logit_y_v"] = logit(s[TARGET_V])
    s["logit_y_d1"] = logit(s[TARGET_V]) - logit(s["rent_burden_50plus_pct_vm1"])
    s["dz"] = logit(s["y"]) - s["logit_y_v"]
    return s


class Imputer:
    """Median imputation plus a missing indicator per column that has gaps in training."""

    def fit(self, X: pd.DataFrame):
        self.med = X.median()
        self.flag = [c for c in X.columns if X[c].isna().any()]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.fillna(self.med).fillna(0)
        for c in self.flag:
            out[f"{c}__missing"] = X[c].isna().astype(float)
        return out


def fit_predict(name: str, tr: pd.DataFrame, te: pd.DataFrame, feats: list[str], seed: int = 0,
                va: pd.DataFrame | None = None, n_trees: int | None = None) -> tuple[np.ndarray, dict]:
    base = te["logit_y_v"].to_numpy()
    info: dict = {}
    if name == "persistence":
        return te[TARGET_V].to_numpy(), info
    if name == "drift":
        return logistic(base + tr["dz"].mean()), info
    if name == "ar_change":
        cols = ["logit_y_v", "logit_y_d1", "acs_age_years"]
        m = LinearRegression().fit(tr[cols], tr["dz"])
        info["coef"] = dict(zip(cols, np.round(m.coef_, 4)))
        return logistic(base + m.predict(te[cols])), info
    if name == "ridge":
        imp = Imputer().fit(tr[feats])
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25))).fit(imp.transform(tr[feats]), tr["dz"])
        info["alpha"] = float(m[-1].alpha_)
        return logistic(base + m.predict(imp.transform(te[feats]))), info
    if name in ("lgbm_change", "lgbm_level"):
        target = "dz" if name == "lgbm_change" else "y"
        params = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_child_samples=20,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                      random_state=seed, verbose=-1, n_estimators=n_trees or 2000)
        m = lgb.LGBMRegressor(**params)
        if va is not None and n_trees is None:
            m.fit(tr[feats], tr[target], eval_set=[(va[feats], va[target])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            info["best_iteration"] = int(m.best_iteration_)
        else:
            m.fit(tr[feats], tr[target])
        p = m.predict(te[feats])
        return (logistic(base + p) if name == "lgbm_change" else np.clip(p, 0, 1)), info
    raise ValueError(name)


MODELS = ["persistence", "drift", "ar_change", "ridge", "lgbm_change", "lgbm_level"]
SEEDED = {"lgbm_change", "lgbm_level"}


def run(s: pd.DataFrame, ev: dict, log) -> tuple[pd.DataFrame, dict]:
    s = prepare(s[s["t"] >= ev["first_t"]])
    feats = feature_columns(s)
    val_t, test_t = ev["temporal"]["val_t"], ev["temporal"]["test_t"]
    tr, va, te = s[s["t"] < min(val_t)], s[s["t"].isin(val_t)], s[s["t"].isin(test_t)]
    log.info("temporal split: train %d (t=%d-%d), val %d, test %d; %d features",
             len(tr), tr["t"].min(), tr["t"].max(), len(va), len(te), len(feats))
    preds, info, trees = [], {}, {}
    for name in MODELS:
        for seed in (ev["seeds"] if name in SEEDED else [0]):
            p, inf = fit_predict(name, tr, te, feats, seed, va)
            trees.setdefault(name, []).append(inf.get("best_iteration"))
            info[f"{name}/seed{seed}"] = inf
            preds.append(te[["nta_code", "t", "borough", "y", "y_persist"]].assign(model=name, seed=seed, split="temporal", yhat=p))
    # Rolling origin
    for T in range(ev.get("rolling_first_test", 2017), int(s["t"].max()) + 1):
        rtr, rva, rte = s[s["t"] <= T - 2], s[s["t"] == T - 1], s[s["t"] == T]
        for name in MODELS:
            for seed in (ev["seeds"] if name in SEEDED else [0]):
                p, _ = fit_predict(name, rtr, rte, feats, seed, rva)
                preds.append(rte[["nta_code", "t", "borough", "y", "y_persist"]].assign(
                    model=name, seed=seed, split=f"rolling:{T}", yhat=p))
    # Leave-one-borough-out, test years only
    trva = s[s["t"] <= max(val_t)]
    for b in sorted(s["borough"].unique()):
        btr, bte = trva[trva["borough"] != b], te[te["borough"] == b]
        for name in MODELS:
            for seed in (ev["seeds"] if name in SEEDED else [0]):
                nt = int(np.median([x for x in trees.get(name, []) if x])) if name in SEEDED else None
                p, _ = fit_predict(name, btr, bte, feats, seed, n_trees=nt)
                preds.append(bte[["nta_code", "t", "borough", "y", "y_persist"]].assign(
                    model=name, seed=seed, split=f"lobo:{b}", yhat=p))
    return pd.concat(preds, ignore_index=True), {"features": feats, "fit_info": info}


def summarise(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pred = pred.assign(split_group=pred["split"].str.split(":").str[0])
    for (split, model), g in pred.groupby(["split_group", "model"]):
        per_seed = pd.DataFrame([scores(h["y"], h["yhat"], h["y_persist"]) for _, h in g.groupby("seed")])
        row = {"split": split, "model": model, "n": int(per_seed["n"].iloc[0]), "seeds": len(per_seed)}
        for c in ["skill_vs_persistence", "r2_change", "rmse", "mae", "r2_level"]:
            row[c] = per_seed[c].mean()
            row[f"{c}_sd"] = per_seed[c].std(ddof=1) if len(per_seed) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["split", "skill_vs_persistence"], ascending=[True, False])


def main(argv: list[str] | None = None) -> Path:
    ap = base_parser(__doc__)
    ap.add_argument("--protocol", choices=["primary", "release"], default=None)
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    ev = cfg["evaluation"]
    protocol = args.protocol or ev["protocol"]
    log = setup_logging("baselines", get_path(cfg, "logs"), args.log_level)
    s = pd.read_csv(get_path(cfg, "processed") / f"forecast_samples_{protocol}.csv")
    pred, info = run(s, ev, log)
    res = resolve_path("results")
    (res / "predictions").mkdir(parents=True, exist_ok=True)
    (res / "tables").mkdir(parents=True, exist_ok=True)
    pred.to_csv(res / "predictions" / f"baselines_{protocol}.csv", index=False)
    summ = summarise(pred)
    out = res / "tables" / f"baselines_{protocol}.csv"
    summ.to_csv(out, index=False)
    temporal = pred[(pred["split"] == "temporal")]
    by_year = {m: json.loads(scores_by(g, "yhat", "t").round(4).to_json(orient="index"))
               for m, g in temporal[temporal["seed"] == 0].groupby("model")}
    rolling = pred[pred["split"].str.startswith("rolling")]
    roll_year = rolling.groupby(["model", "t", "seed"]).apply(
        lambda g: scores(g["y"], g["yhat"], g["y_persist"])["skill_vs_persistence"], include_groups=False) \
        .groupby(["model", "t"]).agg(["mean", "std"]).round(4)
    write_json(res / "tables" / f"baselines_{protocol}.json", {
        "protocol": protocol, "evaluation": ev, "n_features": len(info["features"]), "features": info["features"],
        "summary": json.loads(summ.round(5).to_json(orient="records")), "temporal_by_test_year": by_year,
        "rolling_skill_by_year": {f"{m}/{t}": {"mean": float(r["mean"]), "sd": float(r["std"]) if r["std"] == r["std"] else 0.0}
                                  for (m, t), r in roll_year.iterrows()},
        "fit_info": {k: {kk: (vv if not isinstance(vv, dict) else {a: float(b) for a, b in vv.items()})
                         for kk, vv in v.items()} for k, v in info["fit_info"].items()},
        "note": "Newly evaluated forecasting results. Not comparable to the published same-year R^2 (0.9302).",
    })
    cols = ["split", "model", "n", "skill_vs_persistence", "skill_vs_persistence_sd", "r2_change", "rmse", "r2_level"]
    log.info("results (%s):\n%s", protocol, summ[cols].round(4).to_string(index=False))
    log.info("rolling-origin skill vs persistence by test year:\n%s", roll_year["mean"].unstack("t").to_string())
    return out


if __name__ == "__main__":
    main()
