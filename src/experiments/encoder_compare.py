"""Experiment 5: are the limits DINOv2-specific? Same folds, learners and bootstrap for
every frozen encoder (dinov2-small, clip, resnet50, satlas-aerial).

Per encoder:
  * OOF R2 (cluster and nta5 schemes) of: image, coord_gp + image residual,
    census (no income, no rent) + image residual, census full lag5 + image residual,
    each paired against its non-image counterpart (NTA block bootstrap, B=2000);
  * geography diagnostics: Spearman corr(cosine similarity, centroid distance) over all
    NTA pairs, and share of 5 visual nearest neighbours in the same borough
    (random-pair base rate reported alongside);
  * stability: cross-flight self-retrieval top-1 (2017->2019, both summer flights).
Output: results/cv_audit/encoders.csv, encoders_geo.csv
    python -m src.experiments.encoder_compare [--encoders ...]
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from src.experiments.common import CENSUS_SETS, load, metrics, nta_bootstrap, out_dir
from src.experiments.spatial_audit import Ctx, coord_gp, oof, residual_fusion, ridge_on, year_mean

warnings.filterwarnings("ignore")
EMB = {"dinov2-small": "naip_dinov2-small", "clip": "naip_clip", "resnet50": "naip_resnet50", "satlas": "naip_satlas"}


def geo_diag(D):
    out = {}
    yr = D.d.vintage.to_numpy()
    X = D.img.copy()
    for t in np.unique(yr):
        X[yr == t] -= X[yr == t].mean(0)
    X /= X.std(0) + 1e-9
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    cs, sb, sbr = [], [], []
    for t in np.unique(yr):
        m = yr == t; g = D.d[m]; Xi = X[m]
        S = Xi @ Xi.T
        xy = g[["x", "y_coord"]].to_numpy(); dist = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        iu = np.triu_indices(len(g), 1)
        cs.append(stats.spearmanr(S[iu], dist[iu])[0])
        np.fill_diagonal(S, -np.inf)
        nn = np.argsort(-S, 1)[:, :5]; b = g.borough.to_numpy()
        sb.append((b[nn] == b[:, None]).mean())
        sbr.append((b[iu[0]] == b[iu[1]]).mean())
    out["spearman_sim_dist"] = float(np.mean(cs)); out["nn5_same_borough"] = float(np.mean(sb))
    out["random_same_borough"] = float(np.mean(sbr))
    a, bb = (yr == 2017), (yr == 2019)
    na, nb = D.d.nta_code[a].to_numpy(), D.d.nta_code[bb].to_numpy()
    Xa, Xb = X[a], X[bb]
    common = np.intersect1d(na, nb)
    ia = [np.where(na == c)[0][0] for c in common]; ib = [np.where(nb == c)[0][0] for c in common]
    Sab = Xa[ia] @ Xb[ib].T
    out["self_retrieval_top1_17_19"] = float((Sab.argmax(1) == np.arange(len(common))).mean())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--encoders", nargs="+", default=list(EMB))
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args(argv)
    rows, geo = [], []
    for enc in a.encoders:
        D = load(EMB[enc]); c = Ctx(D)
        geo.append({"encoder": enc, "dim": D.img.shape[1], **geo_diag(D)})
        gp = coord_gp(c)
        L = {"year_mean": year_mean(c), "coord_gp": gp, "image": ridge_on(c, ["img"]),
             "coord_gp+image_resid": residual_fusion(c, gp)}
        for nm, cols, lag in [("census_noinc_norent", CENSUS_SETS["no_income_no_rent"], False),
                              ("census_full_lag5", CENSUS_SETS["full"], True)]:
            base = ridge_on(c, ["tab"], cols, lag)
            L[nm] = base; L[f"{nm}+image_resid"] = residual_fusion(c, base)
        pairs = [("image", "year_mean"), ("image", "coord_gp"), ("coord_gp+image_resid", "coord_gp"),
                 ("census_noinc_norent+image_resid", "census_noinc_norent"),
                 ("census_full_lag5+image_resid", "census_full_lag5")]
        for scheme in ["cluster", "nta5"]:
            P = {k: oof(c, f, scheme) for k, f in L.items()}
            bs = nta_bootstrap(c.d, P, pairs, B=a.B)
            bs = bs[bs.metric == "r2"].assign(encoder=enc, scheme=scheme)
            rows.append(bs)
            print(enc, scheme, {k: round(metrics(c.y, v)["r2"], 3) for k, v in P.items()}, flush=True)
    R = pd.concat(rows)
    R.to_csv(out_dir() / "encoders.csv", index=False)
    G = pd.DataFrame(geo); G.to_csv(out_dir() / "encoders_geo.csv", index=False)
    print(G.round(3).to_string(index=False))
    show = R[R.what.isin(["image", "image - year_mean", "image - coord_gp", "coord_gp+image_resid - coord_gp",
                          "census_noinc_norent+image_resid - census_noinc_norent",
                          "census_full_lag5+image_resid - census_full_lag5"])]
    print(show.pivot_table(index=["scheme", "what"], columns="encoder", values="est").round(3).to_string())
    print(show.assign(ci=lambda x: x.lo.round(3).astype(str) + ".." + x.hi.round(3).astype(str))
          .pivot_table(index=["scheme", "what"], columns="encoder", values="ci", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
