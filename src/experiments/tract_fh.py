"""Tract-level Fay-Herriot gains, validated by data fission, for every target.

Same design as src/experiments/fay_herriot.py (see its docstring): fission parameter a,
f = y + a*eps, g = y - eps/a, eps ~ N(0, psi); every learner and the FH fit (REML, per
vintage) use f only; tracts whose psi was non-finite were median-filled in load_tract; MSE_theta(EBLUP_f) = mean((EBLUP_f - g)^2) - mean(psi(1 + 1/a^2)).
Synthetic covariate = leave-one-cluster-out OOF prediction of: intercept only, coordinate
GP, image (two encoders: dinov2-small and the encoder chosen by --enc2), census lag5
(non-circular; disjoint survey years, hence errors independent of y), census lag5 +
image residual. Native 2020-tract vintages 2021 and 2022.
Output: results/tract_audit/fay_herriot.csv, fay_herriot_reps.csv
    python -m src.experiments.tract_fh [--reps 8] [--a 1.0] [--enc2 clip]
"""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from src.experiments.common import out_dir
from src.experiments.fay_herriot import fh_reml
from src.experiments.spatial_audit import Ctx, oof, residual_fusion, ridge_on
from src.experiments.tract_framework import TARGET_CLASS, coord_gp_tract, covariates, load_tract
from src.utils.config import load_config

warnings.filterwarnings("ignore")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--a", type=float, default=1.0)
    ap.add_argument("--enc2", default="clip")
    ap.add_argument("--targets", nargs="+", default=list(TARGET_CLASS))
    A = ap.parse_args(argv)
    cfg = load_config(None)
    rows, t0 = [], time.time()
    for target in A.targets:
        cov = covariates(target)
        Ds = {e: load_tract(target, e, cfg=cfg) for e in ["dinov2-small", A.enc2]}
        keep = np.isfinite(Ds["dinov2-small"].d.psi.to_numpy())
        cs = {e: Ctx(D) for e, D in Ds.items()}
        c = cs["dinov2-small"]
        y0, psi, yr = c.y.copy(), c.d.psi.to_numpy(), c.yr
        L = {"intercept_only": None, "coord_gp": (c, coord_gp_tract(c)),
             "census_lag5": (c, ridge_on(c, ["tab"], cov, lag=True)),
             "image|dinov2-small": (c, ridge_on(c, ["img"])),
             f"image|{A.enc2}": (cs[A.enc2], ridge_on(cs[A.enc2], ["img"])),
             f"census_lag5+image_resid|{A.enc2}": (cs[A.enc2], residual_fusion(cs[A.enc2], ridge_on(cs[A.enc2], ["tab"], cov, lag=True)))}
        a = A.a
        for r in range(A.reps):
            rng = np.random.default_rng(7919 * r + 13)
            eps = rng.normal(0, np.sqrt(psi))
            f, g = y0 + a * eps, y0 - eps / a
            psi_f, psi_g = psi * (1 + a * a), psi * (1 + 1 / (a * a))
            for cc in cs.values():
                cc.y = f
            for name, spec in L.items():
                x = np.zeros(len(f)) if spec is None else oof(spec[0], spec[1], "cluster")
                theta = np.zeros(len(f)); mm = np.zeros(len(f))
                for t in np.unique(yr):
                    m = (yr == t) & keep
                    X = np.c_[np.ones(m.sum())] if spec is None else np.c_[np.ones(m.sum()), x[m]]
                    theta[m], mm[m], _ = fh_reml(f[m], X, psi_f[m])
                k = keep
                rows.append({"target": target, "class": TARGET_CLASS[target], "rep": r, "covariate": name,
                             "mse_direct": psi_f[k].mean(),
                             "mse_eblup_empirical": ((theta[k] - g[k]) ** 2).mean() - psi_g[k].mean(),
                             "mse_eblup_model": mm[k].mean()})
            print(f"{target} rep {r} ({time.time()-t0:.0f}s)", flush=True)
        for cc in cs.values():
            cc.y = y0
    R = pd.DataFrame(rows)
    R["gain_empirical"] = 1 - R.mse_eblup_empirical / R.mse_direct
    R["gain_model"] = 1 - R.mse_eblup_model / R.mse_direct
    out = out_dir(sub="tract_audit")
    R.to_csv(out / "fay_herriot_reps.csv", index=False)
    S = R.groupby(["target", "class", "covariate"]).agg(
        gain_empirical=("gain_empirical", "mean"),
        gain_se=("gain_empirical", lambda v: v.std(ddof=1) / np.sqrt(len(v))),
        gain_model=("gain_model", "mean")).reset_index()
    S.to_csv(out / "fay_herriot.csv", index=False)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
