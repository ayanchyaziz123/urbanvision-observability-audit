"""Ablations for the tract audit (cluster holdout unless stated; CLIP unless stated).

  A1 head:      ridge on PCs (default) vs gradient-boosted trees on the same PCs
                (HistGradientBoosting, fixed settings, early stopping on an inner
                spatially grouped validation split) - is the linear probe too weak?
  A2 PCA dims:  16, 32, 64 (default), 128 components.
  A3 pooling:   DINOv2 CLS token only / mean patch token only / both (default).
  A4 fusion:    Census + image, direct concatenation vs residual (default).
  A5 blocks:    5, 10 (default), 20 k-means spatial blocks of NTA centroids
                (image-only R2 and increment over coordinates).
Paired differences vs the default with 95% tract-block bootstrap CIs (B).
Output: results/tract_audit/ablation.csv
    python -m src.experiments.tract_ablation [--B 500]
"""
from __future__ import annotations

import argparse
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit

from src.experiments.common import ImageFeat, inner_groups, metrics, nta_bootstrap, out_dir, ridge_nested
from src.experiments.spatial_audit import Ctx, oof, residual_fusion, ridge_on
from src.experiments.tract_framework import TARGET_CLASS, coord_gp_tract, covariates, load_tract
from src.utils.config import get_path, load_config

warnings.filterwarnings("ignore")


def img_ridge(c, n_pca):
    def f(tr, te):
        imf = ImageFeat(n_pca).fit(c.D.img[tr], c.yr[tr])
        g, k = inner_groups(c.d.iloc[tr])
        return ridge_nested(imf.transform(c.D.img[tr], c.yr[tr]), c.y[tr], imf.transform(c.D.img[te], c.yr[te]), g, k)[0]
    return f


def img_gbt(c):
    def f(tr, te):
        imf = ImageFeat(64).fit(c.D.img[tr], c.yr[tr])
        Xtr, Xte = imf.transform(c.D.img[tr], c.yr[tr]), imf.transform(c.D.img[te], c.yr[te])
        g, _ = inner_groups(c.d.iloc[tr])
        a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(Xtr, groups=g))
        m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                                          l2_regularization=1.0, random_state=0, early_stopping=False)
        # choose the number of trees on the grouped validation split, then refit on all
        m.fit(Xtr[a], c.y[tr][a])
        errs = [((c.y[tr][b] - p) ** 2).mean() for p in m.staged_predict(Xtr[b])]
        n = int(np.argmin(errs)) + 1
        m2 = HistGradientBoostingRegressor(max_iter=n, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                                           l2_regularization=1.0, random_state=0, early_stopping=False).fit(Xtr, c.y[tr])
        return m2.predict(Xte)
    return f


def clusters(cfg, k):
    g = gpd.read_file(get_path(cfg, "boundaries") / "nta2020.geojson").to_crs(2263).set_index("nta2020")
    return g.geometry.centroid


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--B", type=int, default=500)
    a = ap.parse_args(argv)
    cfg = load_config(None)
    cent = clusters(cfg, 10)
    rows = []
    for t in TARGET_CLASS:
        cov = covariates(t)
        D = load_tract(t, "clip", cfg=cfg); c = Ctx(D)
        P = {"default(ridge,64,resid)": oof(c, ridge_on(c, ["img"]), "cluster")}
        P["A1 gbt head"] = oof(c, img_gbt(c), "cluster")
        for k in (16, 32, 128):
            P[f"A2 pca{k}"] = oof(c, img_ridge(c, k), "cluster")
        base = ridge_on(c, ["tab"], cov)
        P["census"] = oof(c, base, "cluster")
        P["A4 census+image resid(default)"] = oof(c, residual_fusion(c, base), "cluster")
        P["A4 census+image direct"] = oof(c, ridge_on(c, ["tab", "img"], cov), "cluster")
        pairs = [("A1 gbt head", "default(ridge,64,resid)")] + [(f"A2 pca{k}", "default(ridge,64,resid)") for k in (16, 32, 128)] + \
                [("A4 census+image direct", "A4 census+image resid(default)"), ("A4 census+image resid(default)", "census")]
        bs = nta_bootstrap(c.d, P, pairs, B=a.B); rows.append(bs[bs.metric == "r2"].assign(target=t, ablation="A1/A2/A4"))
        # A3 pooling (DINOv2)
        Dd = load_tract(t, "dinov2-small", cfg=cfg)
        full = Dd.img.copy(); Q = {}
        for nm, sl in [("A3 dinov2 cls+mean(default)", slice(0, 768)), ("A3 dinov2 cls only", slice(0, 384)),
                       ("A3 dinov2 mean only", slice(384, 768))]:
            Dd.img = full[:, sl]; cd = Ctx(Dd); Q[nm] = oof(cd, ridge_on(cd, ["img"]), "cluster")
        Dd.img = full
        bs = nta_bootstrap(Dd.d, Q, [("A3 dinov2 cls only", "A3 dinov2 cls+mean(default)"),
                                     ("A3 dinov2 mean only", "A3 dinov2 cls+mean(default)")], B=a.B)
        rows.append(bs[bs.metric == "r2"].assign(target=t, ablation="A3"))
        # A5 spatial block size
        for k in (5, 10, 20):
            ntas = sorted(D.d.nta_code.unique())
            xy = np.c_[cent.loc[ntas].x, cent.loc[ntas].y]
            lab = dict(zip(ntas, KMeans(k, n_init=20, random_state=0).fit_predict(xy)))
            D.d["cluster"] = D.d.nta_code.map(lab).astype(int); c = Ctx(D)
            R = {f"A5 k{k} image": oof(c, ridge_on(c, ["img"]), "cluster"),
                 f"A5 k{k} coord": oof(c, coord_gp_tract(c), "cluster"),
                 f"A5 k{k} coord+image": oof(c, residual_fusion(c, coord_gp_tract(c)), "cluster")}
            bs = nta_bootstrap(c.d, R, [(f"A5 k{k} coord+image", f"A5 k{k} coord")], B=a.B)
            rows.append(bs[bs.metric == "r2"].assign(target=t, ablation="A5"))
        print(t, "done", flush=True)
    A = pd.concat(rows); A.to_csv(out_dir(sub="tract_audit") / "ablation.csv", index=False)
    pd.set_option("display.width", 250)
    print(A[["target", "what", "est", "lo", "hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
