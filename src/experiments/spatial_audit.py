"""Experiments 1-3 (+ part of 7): geographic shortcuts, Census leakage, residual fusion.

Every learner is a function learner(tr, te) -> predictions for te, using only rows tr
for fitting and for hyper-parameter selection (nested spatial CV, see common.py).
Out-of-fold (OOF) predictions are collected under three outer schemes:
  cluster  leave-one-spatial-cluster-out (10 k-means clusters of NTA centroids; primary)
  nta5     5-fold grouped by NTA
  borough  leave-one-borough-out
Residual fusion: the base learner's OOF residuals on the training fold (inner
cross-fitting) are regressed on image PCs with ridge; alpha is chosen by inner spatial
CV from a grid that includes 1e8 (i.e. zero correction).

Outputs (results/cv_audit/):
  oof_<scheme>.csv          OOF predictions of every learner
  metrics_<scheme>.csv      R2 / RMSE / MAE + NTA-block-bootstrap 95% CIs, paired diffs
  morans_cluster.csv        Moran's I of target, predictions and residuals (primary scheme)
  reconstruction.csv        how much of the target simple Census ratios reconstruct
  spatial_audit.json        run metadata

    python -m src.experiments.spatial_audit [--schemes cluster nta5 borough] [--B 2000]
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.experiments.common import (ALPHAS, CENSUS_SETS, ImageFeat, TabFeat, inner_groups,
                                    knn_nested, load, metrics, morans_by_year, nta_bootstrap,
                                    out_dir, outer_folds, ridge_nested, select_alpha)

warnings.filterwarnings("ignore")
ZERO_ALPHAS = np.r_[ALPHAS, 1e8]


class Ctx:
    def __init__(self, D):
        self.D, self.d = D, D.d
        self.y = D.d.y.to_numpy()
        self.yr = D.d.vintage.to_numpy()
        self.xy = D.d[["x", "y_coord"]].to_numpy()


# ------------------------------------------------------------------ learner factory
def year_mean(c: Ctx):
    def f(tr, te):
        m = pd.Series(c.y[tr]).groupby(c.yr[tr]).mean()
        return np.array([m.get(t, c.y[tr].mean()) for t in c.yr[te]])
    return f


def _year_demean(c, tr):
    m = pd.Series(c.y[tr]).groupby(c.yr[tr]).mean()
    mu = lambda ix: np.array([m.get(t, c.y[tr].mean()) for t in c.yr[ix]])  # noqa: E731
    return mu


def borough_fe(c: Ctx):
    def f(tr, te):
        mu = _year_demean(c, tr)
        r = pd.Series(c.y[tr] - mu(tr)).groupby(c.d.borough.to_numpy()[tr]).mean()
        return mu(te) + np.array([r.get(b, 0.0) for b in c.d.borough.to_numpy()[te]])
    return f


def coord_knn(c: Ctx):
    def f(tr, te):
        mu = _year_demean(c, tr)
        g, k = inner_groups(c.d.iloc[tr])
        out = np.zeros(len(te))
        # neighbours from the same vintage (an NTA's own other years are never in train)
        for t in np.unique(c.yr[te]):
            a, b = tr[c.yr[tr] == t], te[c.yr[te] == t]
            if len(a) == 0:
                out[c.yr[te] == t] = mu(b)
                continue
            ga = g[c.yr[tr] == t]
            kk = min(k, len(np.unique(ga)))
            p, _ = knn_nested(c.xy[a], c.y[a] - mu(a), c.xy[b], ga, kk) if kk >= 2 else (np.zeros(len(b)), 0)
            out[c.yr[te] == t] = mu(b) + p
        return out
    return f


def coord_gp(c: Ctx):
    """Kriging-style GP on centroid coordinates (km); kernel hyper-parameters by
    marginal likelihood on the training fold only; year means removed first."""
    def f(tr, te):
        mu = _year_demean(c, tr)
        r = c.y[tr] - mu(tr)
        k = ConstantKernel(r.var(), (1e-6, 1)) * RBF(3.0, (0.3, 50)) + WhiteKernel(r.var() / 2, (1e-7, 1))
        gp = GaussianProcessRegressor(k, normalize_y=False, random_state=0, n_restarts_optimizer=2)
        gp.fit(c.xy[tr], r)
        return mu(te) + gp.predict(c.xy[te])
    return f


def ridge_on(c: Ctx, blocks: list[str], cols: list[str] | None = None, lag: bool = False):
    """Ridge on any combination of blocks: 'img' (PCs), 'tab' (Census cols), 'poly'
    (cubic polynomial of coordinates); year dummies always included."""
    T = c.D.census_lag5 if lag else c.D.census

    def build(tr, te):
        tf = TabFeat(cols if "tab" in blocks else []).fit(T.iloc[tr], c.yr[tr])
        Xtr, Xte = [tf.transform(T.iloc[tr], c.yr[tr])], [tf.transform(T.iloc[te], c.yr[te])]
        if "img" in blocks:
            imf = ImageFeat().fit(c.D.img[tr], c.yr[tr])
            Xtr.append(imf.transform(c.D.img[tr], c.yr[tr])); Xte.append(imf.transform(c.D.img[te], c.yr[te]))
        if "poly" in blocks:
            sc = StandardScaler().fit(c.xy[tr])
            pf = PolynomialFeatures(3, include_bias=False)
            Xtr.append(pf.fit_transform(sc.transform(c.xy[tr]))); Xte.append(pf.transform(sc.transform(c.xy[te])))
        return np.hstack(Xtr), np.hstack(Xte)

    def f(tr, te):
        Xtr, Xte = build(tr, te)
        g, k = inner_groups(c.d.iloc[tr])
        return ridge_nested(Xtr, c.y[tr], Xte, g, k)[0]
    return f


def residual_fusion(c: Ctx, base, log: list | None = None, tag: str = ""):
    """base(tr, te) + ridge(image PCs -> base residual). Training residuals are OOF
    (inner cross-fitting over spatial groups); alpha grid includes 1e8 = zero correction."""
    def f(tr, te):
        g, k = inner_groups(c.d.iloc[tr])
        oof = np.zeros(len(tr))
        for a, b in GroupKFold(k).split(tr, groups=g):
            oof[b] = base(tr[a], tr[b])
        r = c.y[tr] - oof
        imf = ImageFeat().fit(c.D.img[tr], c.yr[tr])
        Itr, Ite = imf.transform(c.D.img[tr], c.yr[tr]), imf.transform(c.D.img[te], c.yr[te])
        alpha = select_alpha(Itr, r, g, k, ZERO_ALPHAS)
        corr = Ridge(alpha=alpha).fit(Itr, r).predict(Ite)
        if log is not None:
            log.append({"learner": tag, "alpha": float(alpha), "zero_correction": bool(alpha >= 1e8),
                        "corr_sd": float(corr.std())})
        return base(tr, te) + corr
    return f


def oof(c: Ctx, learner, scheme: str) -> np.ndarray:
    from src.experiments.common import INNER  # noqa: PLC0415
    INNER["mode"] = {"nta5": "unit", "unit5": "unit", "group5": "group"}.get(scheme, "cluster")
    out = np.full(len(c.y), np.nan)
    for tr, te in outer_folds(c.d, scheme):
        out[te] = learner(tr, te)
    return out


# --------------------------------------------------------------------------- main
def learners(c: Ctx, log: list):
    L = {
        "year_mean": year_mean(c),
        "borough_fe": borough_fe(c),
        "coord_poly": ridge_on(c, ["poly"]),
        "coord_knn": coord_knn(c),
        "coord_gp": coord_gp(c),
        "image": ridge_on(c, ["img"]),
        "coord_poly+image_direct": ridge_on(c, ["poly", "img"]),
    }
    L["coord_gp+image_resid"] = residual_fusion(c, L["coord_gp"], log, "coord_gp+image_resid")
    for lag in (False, True):
        sfx = "_lag5" if lag else ""
        for name, cols in CENSUS_SETS.items():
            base = ridge_on(c, ["tab"], cols, lag)
            L[f"census_{name}{sfx}"] = base
            L[f"census_{name}{sfx}+image_direct"] = ridge_on(c, ["tab", "img"], cols, lag)
            L[f"census_{name}{sfx}+image_resid"] = residual_fusion(c, base, log, f"census_{name}{sfx}+image_resid")
    return L


PAIRS = [("image", "year_mean"), ("image", "coord_gp"), ("image", "borough_fe"),
         ("coord_gp+image_resid", "coord_gp"), ("coord_poly+image_direct", "coord_poly")]
for _lag in ("", "_lag5"):
    for _n in CENSUS_SETS:
        PAIRS += [(f"census_{_n}{_lag}+image_resid", f"census_{_n}{_lag}"),
                  (f"census_{_n}{_lag}+image_direct", f"census_{_n}{_lag}")]
    PAIRS += [(f"census_no_income_no_rent{_lag}", "image")]


def reconstruction(c: Ctx) -> pd.DataFrame:
    """Does a single contemporaneous Census ratio reconstruct the target?"""
    rows = []
    for lag in (False, True):
        T = c.D.census_lag5 if lag else c.D.census
        for v in ["rent_to_income", "log_renter_median_income", "log_median_gross_rent",
                  "renter_share", "unemployment_rate"]:
            x = T[v].to_numpy()
            rows.append({"covariate": v, "vintage": "t-5" if lag else "t",
                         "pearson_r": float(np.corrcoef(x, c.y)[0, 1]),
                         "spatial_oof_r2": metrics(c.y, oof(c, ridge_on(c, ["tab"], [v], lag), "cluster"))["r2"]})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--schemes", nargs="+", default=["cluster", "nta5", "borough"])
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args(argv)
    t0 = time.time()
    D = load()
    c = Ctx(D)
    out = out_dir()
    meta = {"n_rows": len(c.y), "n_ntas": int(c.d.nta_code.nunique()), "years": sorted(map(int, np.unique(c.yr))),
            "var_y": float(c.y.var()), "mean_psi": float(c.d.psi.mean()), "schemes": {}}
    for scheme in a.schemes:
        log: list = []
        L = learners(c, log)
        P = {}
        for name, f in L.items():
            P[name] = oof(c, f, scheme)
            print(f"[{scheme}] {name:42s} R2={metrics(c.y, P[name])['r2']:+.3f}  ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(P).assign(nta_code=c.d.nta_code, vintage=c.yr, y=c.y, psi=c.d.psi).to_csv(out / f"oof_{scheme}.csv", index=False)
        bs = nta_bootstrap(c.d, P, PAIRS, B=a.B)
        bs.to_csv(out / f"metrics_{scheme}.csv", index=False)
        zl = pd.DataFrame(log)
        meta["schemes"][scheme] = {
            "zero_correction_rate": zl.groupby("learner").zero_correction.mean().round(2).to_dict() if len(zl) else {}}
        if scheme == "cluster":
            rows = [dict(zip(["what", "morans_i", "p"], ["target y", *morans_by_year(c.d, c.y, D.W, D.ntas)]))]
            for name, p in P.items():
                rows.append(dict(zip(["what", "morans_i", "p"], [f"pred {name}", *morans_by_year(c.d, p, D.W, D.ntas)])))
                rows.append(dict(zip(["what", "morans_i", "p"], [f"resid {name}", *morans_by_year(c.d, c.y - p, D.W, D.ntas)])))
            pd.DataFrame(rows).to_csv(out / "morans_cluster.csv", index=False)
    if "cluster" in a.schemes:
        reconstruction(c).to_csv(out / "reconstruction.csv", index=False)
    meta["seconds"] = round(time.time() - t0)
    (out / "spatial_audit.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
