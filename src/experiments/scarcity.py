"""Experiment 4: does imagery help when labelled neighbourhoods or Census covariates are scarce?

Outer scheme: leave-one-spatial-cluster-out (identical holdouts for every setting).
Within each outer training fold a fraction f of the training NTAs (all their years) is
kept, sampled with seed s; test sets never change. Covariate scenarios:
  full               all Census covariates (contemporaneous)
  no_income_no_rent  only vacancy, renter share, unemployment, transit, crowding
  none               no Census covariates (image vs. year mean vs. coordinates)
Learners: census-only, image-only, direct fusion, residual fusion (see spatial_audit).

Output: results/cv_audit/scarcity.csv (one row per f x seed x learner) and
        scarcity_summary.csv (mean, sd over seeds; paired diffs vs census-only).
    python -m src.experiments.scarcity [--fractions 0.1 0.25 0.5 0.75 1] [--seeds 0 1 2 3 4]
"""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from src.experiments.common import CENSUS_SETS, unit_ids, load, metrics, out_dir, outer_folds
from src.experiments.spatial_audit import Ctx, coord_gp, residual_fusion, ridge_on, year_mean

warnings.filterwarnings("ignore")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args(argv)
    c = Ctx(load())
    L = {"year_mean": year_mean(c), "coord_gp": coord_gp(c), "image": ridge_on(c, ["img"])}
    for s in ["full", "no_income_no_rent"]:
        base = ridge_on(c, ["tab"], CENSUS_SETS[s])
        L[f"census_{s}"] = base
        L[f"census_{s}+image_direct"] = ridge_on(c, ["tab", "img"], CENSUS_SETS[s])
        L[f"census_{s}+image_resid"] = residual_fusion(c, base)
    folds = list(outer_folds(c.d, "cluster"))
    rows, t0 = [], time.time()
    for f in a.fractions:
        for seed in (a.seeds if f < 1 else a.seeds[:1]):
            rng = np.random.default_rng(seed)
            sub = []
            for tr, te in folds:
                ntas = np.unique(unit_ids(c.d).to_numpy()[tr])
                keep = rng.choice(ntas, max(4, int(round(f * len(ntas)))), replace=False)
                sub.append((tr[np.isin(unit_ids(c.d).to_numpy()[tr], keep)], te))
            for name, fn in L.items():
                pred = np.full(len(c.y), np.nan)
                for tr, te in sub:
                    pred[te] = fn(tr, te)
                rows.append({"fraction": f, "seed": seed, "learner": name, **metrics(c.y, pred)})
            print(f"f={f} seed={seed} done ({time.time()-t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows)
    out = out_dir()
    R.to_csv(out / "scarcity.csv", index=False)
    S = R.groupby(["fraction", "learner"]).r2.agg(["mean", "std", "count"]).reset_index()
    # paired (same seed, same subsample) differences vs the matching census-only learner
    piv = R.pivot_table(index=["fraction", "seed"], columns="learner", values="r2")
    diffs = []
    for s in ["full", "no_income_no_rent"]:
        for k in ["image_direct", "image_resid"]:
            d = piv[f"census_{s}+{k}"] - piv[f"census_{s}"]
            diffs.append(d.groupby(level=0).agg(["mean", "std", "min", "max"]).assign(what=f"census_{s}+{k} - census_{s}"))
    d = piv["image"] - piv["coord_gp"]
    diffs.append(d.groupby(level=0).agg(["mean", "std", "min", "max"]).assign(what="image - coord_gp"))
    d = piv["image"] - piv["year_mean"]
    diffs.append(d.groupby(level=0).agg(["mean", "std", "min", "max"]).assign(what="image - year_mean"))
    S.to_csv(out / "scarcity_summary.csv", index=False)
    D = pd.concat(diffs).reset_index()
    D.to_csv(out / "scarcity_diffs.csv", index=False)
    print(S.pivot(index="learner", columns="fraction", values="mean").round(3).to_string())
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
