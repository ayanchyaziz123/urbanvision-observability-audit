"""Why do model-based and fission-validated Fay-Herriot gains disagree? Sensitivity to the
sampling-variance input psi.

Hypothesis H(c): the true sampling variance is c * psi, where psi = (MOE/1.645)^2 from
published ACS MOEs. Under H(c) both evaluations change:
  * FH is fitted with c*psi (REML for the model variance s2v, EBLUP, Prasad-Rao MSE);
  * fission uses eps ~ N(0, c*psi), f = y + a*eps, g = y - eps/a, and subtracts
    c*psi*(1 + 1/a^2).
Fission is unbiased only if H(c) is true (Cov(f, g | theta) = psi_true - c*psi), so the
c at which model-based and validated gains agree is the variance scale most consistent
with the FH model; a large departure from c = 1 indicates that MOE-derived psi (or the
Gaussian/known-variance FH assumptions) is misspecified for that target.
Additional diagnostics per target and c: REML s2v, share of areas with s2v hitting 0,
variance of standardised residuals (y - x'b)/sqrt(s2v + c*psi) (should be ~1), absolute
MSEs (relative gains are unstable when psi is tiny, as for the density targets).
Covariates: intercept, census lag5 (non-circular), image (CLIP), all OOF on f.
Output: results/tract_audit/fh_sensitivity.csv, fh_sensitivity_reps.csv
    python -m src.experiments.tract_fh_sensitivity [--c 0.5 1 2 4] [--reps 6]
"""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from src.experiments.common import out_dir
from src.experiments.fay_herriot import fh_reml
from src.experiments.spatial_audit import Ctx, oof, ridge_on
from src.experiments.tract_framework import TARGET_CLASS, covariates, load_tract
from src.utils.config import load_config

warnings.filterwarnings("ignore")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--c", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--a", type=float, default=1.0)
    A = ap.parse_args(argv)
    cfg = load_config(None)
    rows, t0 = [], time.time()
    for target in TARGET_CLASS:
        cov = covariates(target)
        D = load_tract(target, "clip", cfg=cfg); c = Ctx(D)
        y0, psi0, yr = c.y.copy(), c.d.psi.to_numpy(), c.yr
        L = {"intercept_only": None, "census_lag5": ridge_on(c, ["tab"], cov, lag=True), "image|clip": ridge_on(c, ["img"])}
        for cs in A.c:
            psi = cs * psi0
            for r in range(A.reps):
                rng = np.random.default_rng(104729 * r + int(100 * cs))
                eps = rng.normal(0, np.sqrt(psi))
                f, g = y0 + A.a * eps, y0 - eps / A.a
                psi_f, psi_g = psi * (1 + A.a ** 2), psi * (1 + 1 / A.a ** 2)
                c.y = f
                for name, fn in L.items():
                    x = np.zeros(len(f)) if fn is None else oof(c, fn, "cluster")
                    theta = np.zeros(len(f)); mm = np.zeros(len(f)); z = np.zeros(len(f)); s2s = []
                    for t in np.unique(yr):
                        m = yr == t
                        X = np.c_[np.ones(m.sum())] if fn is None else np.c_[np.ones(m.sum()), x[m]]
                        theta[m], mm[m], s2 = fh_reml(f[m], X, psi_f[m]); s2s.append(s2)
                        b = np.linalg.lstsq(X / np.sqrt(s2 + psi_f[m])[:, None], f[m] / np.sqrt(s2 + psi_f[m]), rcond=None)[0]
                        z[m] = (f[m] - X @ b) / np.sqrt(s2 + psi_f[m])
                    rows.append({"target": target, "c": cs, "rep": r, "covariate": name,
                                 "mse_direct": psi_f.mean(), "mse_emp": ((theta - g) ** 2).mean() - psi_g.mean(),
                                 "mse_model": mm.mean(), "s2v": float(np.mean(s2s)),
                                 "s2v_zero": float(np.mean(np.array(s2s) == 0)), "std_resid_var": float(z.var())})
                c.y = y0
            print(f"{target} c={cs} ({time.time()-t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows)
    R["gain_emp"] = 1 - R.mse_emp / R.mse_direct
    R["gain_model"] = 1 - R.mse_model / R.mse_direct
    out = out_dir(sub="tract_audit"); R.to_csv(out / "fh_sensitivity_reps.csv", index=False)
    S = R.groupby(["target", "covariate", "c"]).agg(
        gain_emp=("gain_emp", "mean"), gain_emp_se=("gain_emp", lambda v: v.std(ddof=1) / np.sqrt(len(v))),
        gain_model=("gain_model", "mean"), mse_emp=("mse_emp", "mean"), mse_model=("mse_model", "mean"),
        mse_direct=("mse_direct", "mean"), s2v=("s2v", "mean"), std_resid_var=("std_resid_var", "mean")).reset_index()
    S["gap_model_minus_emp"] = S.gain_model - S.gain_emp
    S.to_csv(out / "fh_sensitivity.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
