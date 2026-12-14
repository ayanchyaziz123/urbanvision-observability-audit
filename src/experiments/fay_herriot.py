"""Experiment 7b: validated Fay-Herriot (FH) gains via data fission.

FH model per vintage: y_i = x_i'b + v_i + e_i, v ~ N(0, s2v), e ~ N(0, psi_i) (psi from
ACS MOE). s2v by REML; EBLUP theta_i = g_i y_i + (1 - g_i) x_i'b, g_i = s2v / (s2v + psi_i).
x_i = [1, OOF prediction of a learner] (leave-one-spatial-cluster-out), so the
"synthetic" part never sees area i's own value.

Why fission: the true theta is unknown, so the gain of the EBLUP over the direct estimate
cannot be checked against truth. With eps ~ N(0, psi), f = y + a*eps and g = y - eps/a are
independent given theta (Gaussian errors, known psi; Leiner et al.'s data fission). We
run the whole pipeline (learner + FH) on f, whose error variance is psi(1+a^2), and score
against g:  MSE_theta(EBLUP_f) = E[(EBLUP_f - g)^2] - psi(1 + 1/a^2)  (unbiased),
compared with the direct estimate's MSE psi(1+a^2) and with FH's own Prasad-Rao MSE.

Caveat built into the design: covariates that share sampling error with y (contemporaneous
ACS) violate the independence of g; their "gain" is biased upward and is reported only as
a flagged contrast. Lagged (t-5, disjoint survey years), image and coordinate covariates
are valid.

Output: results/cv_audit/fay_herriot.csv, fay_herriot_reps.csv
    python -m src.experiments.fay_herriot [--reps 20] [--a 0.5 1.0]
"""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src.experiments.common import CENSUS_SETS, load, out_dir
from src.experiments.spatial_audit import Ctx, coord_gp, oof, residual_fusion, ridge_on, year_mean

warnings.filterwarnings("ignore")


def fh_reml(y, X, psi):
    def nll(ls):
        s2 = np.exp(ls); vi = 1 / (s2 + psi)
        XtVX = X.T @ (X * vi[:, None])
        b = np.linalg.solve(XtVX, X.T @ (vi * y))
        r = y - X @ b
        return 0.5 * (np.log(s2 + psi).sum() + np.linalg.slogdet(XtVX)[1] + (vi * r * r).sum())
    lo = np.log(1e-8); hi = np.log(10 * y.var() + 1e-6)
    res = minimize_scalar(nll, bounds=(lo, hi), method="bounded")
    s2 = float(np.exp(res.x))
    if nll(lo) <= res.fun:      # boundary solution: synthetic estimator
        s2 = 0.0
    vi = 1 / (s2 + psi)
    XtVX = X.T @ (X * vi[:, None]); Ainv = np.linalg.inv(XtVX)
    b = Ainv @ (X.T @ (vi * y))
    gam = s2 / (s2 + psi)
    theta = gam * y + (1 - gam) * (X @ b)
    g1 = gam * psi
    g2 = (1 - gam) ** 2 * np.einsum("ij,jk,ik->i", X, Ainv, X)
    var_s2 = 2 / (vi ** 2).sum()
    g3 = psi ** 2 / (s2 + psi) ** 3 * var_s2
    return theta, g1 + g2 + 2 * g3, s2


def learners(c):
    L = {"intercept_only": None, "year_mean": year_mean(c), "coord_gp": coord_gp(c), "image": ridge_on(c, ["img"])}
    L["coord_gp+image_resid"] = residual_fusion(c, L["coord_gp"])
    for s in ["full", "no_income_no_rent"]:
        base = ridge_on(c, ["tab"], CENSUS_SETS[s], lag=True)
        L[f"census_{s}_lag5"] = base
        L[f"census_{s}_lag5+image_resid"] = residual_fusion(c, base)
    L["census_full_CONTEMP(biased)"] = ridge_on(c, ["tab"], CENSUS_SETS["full"])
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--a", type=float, nargs="+", default=[0.5, 1.0])
    A = ap.parse_args(argv)
    c = Ctx(load())
    y0, psi, yr = c.y.copy(), c.d.psi.to_numpy(), c.yr
    L = learners(c)
    rows, t0 = [], time.time()
    for a in A.a:
        for r in range(A.reps):
            rng = np.random.default_rng(1000 * r + int(10 * a))
            eps = rng.normal(0, np.sqrt(psi))
            f, g = y0 + a * eps, y0 - eps / a
            psi_f, psi_g = psi * (1 + a * a), psi * (1 + 1 / (a * a))
            c.y = f                                   # every learner now trains on f only
            for name, fn in L.items():
                x = np.zeros(len(f)) if fn is None else oof(c, fn, "cluster")
                theta = np.zeros(len(f)); mse_model = np.zeros(len(f)); s2s = []
                for t in np.unique(yr):
                    m = yr == t
                    X = np.c_[np.ones(m.sum())] if fn is None else np.c_[np.ones(m.sum()), x[m]]
                    theta[m], mse_model[m], s2 = fh_reml(f[m], X, psi_f[m])
                    s2s.append(s2)
                emp = ((theta - g) ** 2).mean() - psi_g.mean()
                syn = ((x - g) ** 2).mean() - psi_g.mean() if fn is not None else np.nan
                rows.append({"a": a, "rep": r, "covariate": name, "mse_direct": psi_f.mean(),
                             "mse_eblup_empirical": emp, "mse_eblup_model": mse_model.mean(),
                             "mse_synthetic_empirical": syn, "s2v_mean": float(np.mean(s2s))})
            print(f"a={a} rep={r} ({time.time()-t0:.0f}s)", flush=True)
    c.y = y0
    R = pd.DataFrame(rows)
    R["gain_empirical"] = 1 - R.mse_eblup_empirical / R.mse_direct
    R["gain_model"] = 1 - R.mse_eblup_model / R.mse_direct
    out = out_dir()
    R.to_csv(out / "fay_herriot_reps.csv", index=False)
    S = R.groupby(["a", "covariate"]).agg(
        gain_empirical=("gain_empirical", "mean"), gain_emp_se=("gain_empirical", lambda v: v.std() / np.sqrt(len(v))),
        gain_model=("gain_model", "mean"), s2v=("s2v_mean", "mean"),
        synthetic_mse_ratio=("mse_synthetic_empirical", lambda v: np.nan)).reset_index()
    S["synthetic_mse_ratio"] = (R.groupby(["a", "covariate"]).apply(
        lambda d: d.mse_synthetic_empirical.mean() / d.mse_direct.mean())).to_numpy()
    S.to_csv(out / "fay_herriot.csv", index=False)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
