"""Experiment 6: can imagery help estimate rent burden in an UNSEEN year?

Prediction date: 31 Dec of year T, T in {2019, 2021, 2022} (primary protocol, as in the
forecasting work). Admissible at that date:
  * labels (ACS 5-yr vintages) s <= T-1: vintage T is released only in late T+1;
    training pairs are (NAIP s, ACS s) for NAIP years s < T;
  * Census covariates from vintage T-1 ("lag1", survey years T-5..T-1: overlaps the
    target's T-4..T in 4 of 5 years, so it shares most of its sampling error) or T-5
    ("lag5", disjoint survey years);
  * the year-T NAIP flight (acquired Jul-Nov of T, before the date). Its per-flight
    mean (label-free, all NTAs) is used to centre the year-T embeddings.
Settings
  A  new places + new year: leave-one-spatial-cluster-out x (train s < T, test year T)
  B  seen places, new year (nowcast): persistence y_{T-1} plus a ridge correction of
     y_s - y_{s-1} from image level PCs, or from image change (flight s minus the
     previous flight); alpha by inner spatial CV, grid includes zero correction.
Output: results/cv_audit/temporal_generalization.csv
    python -m src.experiments.temporal_generalization
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler

from src.experiments.common import CENSUS_SETS, N_PCA, _census_frame, load, metrics, out_dir, outer_folds, ridge_nested
from src.experiments.spatial_audit import ZERO_ALPHAS
from src.utils.config import get_path, load_config

warnings.filterwarnings("ignore")
TESTS = [2019, 2021, 2022]


def main():
    cfg = load_config(None)
    D = load(cfg=cfg); d = D.d
    yr, y = d.vintage.to_numpy(), d.y.to_numpy()
    # label-free per-flight centring (each flight's own mean over all NTAs)
    Xc = D.img.copy()
    for t in np.unique(yr):
        Xc[yr == t] -= Xc[yr == t].mean(0)
    panel = pd.read_csv(get_path(cfg, "processed") / "nta_acs_panel.csv")
    cf = _census_frame(panel)
    yp = panel.set_index(["nta_code", "vintage"]).rent_burden_50plus_pct

    def cov(lag):
        k = d[["nta_code", "vintage"]].assign(v=d.vintage - lag)
        return k.merge(cf.rename(columns={"vintage": "v"}), on=["nta_code", "v"], how="left")[CENSUS_SETS["full"]]
    C1, C5 = cov(1), cov(5)
    y_prev = np.array([yp.get((n, t - 1), np.nan) for n, t in zip(d.nta_code, yr)])
    # previous flight for image change
    prev_flight = {2019: 2017, 2021: 2019, 2022: 2021}
    key = {(n, t): i for i, (n, t) in enumerate(zip(d.nta_code, yr))}
    dimg = np.array([Xc[i] - Xc[key[(n, prev_flight[t])]] if t in prev_flight else np.full(Xc.shape[1], np.nan)
                     for i, (n, t) in enumerate(zip(d.nta_code, yr))])
    xy = d[["x", "y_coord"]].to_numpy()
    clusters = d.cluster.to_numpy()
    rows = []

    def pcs(tr, te, M):
        sc = StandardScaler().fit(M[tr]); p = PCA(min(N_PCA, len(tr) - 1), random_state=0).fit(sc.transform(M[tr]))
        return p.transform(sc.transform(M[tr])), p.transform(sc.transform(M[te]))

    def tab(tr, te, C, cols):
        med = C.iloc[tr][cols].median(); sc = StandardScaler().fit(C.iloc[tr][cols].fillna(med))
        return sc.transform(C.iloc[tr][cols].fillna(med)), sc.transform(C.iloc[te][cols].fillna(med))

    def k_inner(tr):
        return min(5, len(np.unique(clusters[tr])))

    for T in TESTS:
        # ---------------- Setting A: new places + new year
        P = {k: np.full(len(y), np.nan) for k in ["train_mean", "coord_gp", "image", "census_lag1_full",
                                                    "census_lag5_full", "census_lag5_noinc_norent", "census_lag1_noinc_norent"]}
        test_rows = np.where(yr == T)[0]
        for otr, ote in outer_folds(d, "cluster"):
            tr = otr[yr[otr] < T]; te = ote[yr[ote] == T]
            if len(te) == 0:
                continue
            g, k = clusters[tr], k_inner(tr)
            P["train_mean"][te] = y[tr].mean()
            kern = ConstantKernel(y[tr].var(), (1e-6, 1)) * RBF(3.0, (0.3, 50)) + WhiteKernel(y[tr].var() / 2, (1e-7, 1))
            P["coord_gp"][te] = y[tr].mean() + GaussianProcessRegressor(kern, random_state=0).fit(xy[tr], y[tr] - y[tr].mean()).predict(xy[te])
            a, b = pcs(tr, te, Xc); P["image"][te] = ridge_nested(a, y[tr], b, g, k)[0]
            for nm, C, cols in [("census_lag1_full", C1, CENSUS_SETS["full"]), ("census_lag5_full", C5, CENSUS_SETS["full"]),
                                ("census_lag1_noinc_norent", C1, CENSUS_SETS["no_income_no_rent"]),
                                ("census_lag5_noinc_norent", C5, CENSUS_SETS["no_income_no_rent"])]:
                a, b = tab(tr, te, C, cols); P[nm][te] = ridge_nested(a, y[tr], b, g, k)[0]
        for nm, p in P.items():
            rows.append({"setting": "A_new_place_new_year", "T": T, "model": nm, **metrics(y[test_rows], p[test_rows])})

        # ---------------- Setting B: seen places, new year (nowcast on persistence)
        tr = np.where((yr < T) & ~np.isnan(y_prev))[0]
        te = test_rows
        dy = y - y_prev
        g, k = clusters[tr], k_inner(tr)
        persist = y_prev[te]
        rows.append({"setting": "B_nowcast", "T": T, "model": "persistence", **metrics(y[te], persist)})
        a, b = pcs(tr, te, Xc)
        rows.append({"setting": "B_nowcast", "T": T, "model": "persistence+image_level",
                     **metrics(y[te], persist + ridge_nested(a, dy[tr], b, g, k, ZERO_ALPHAS)[0])})
        trc = tr[~np.isnan(dimg[tr, 0])]
        if len(trc) > 20 and T in prev_flight:
            a, b = pcs(trc, te, dimg)
            rows.append({"setting": "B_nowcast", "T": T, "model": "persistence+image_change",
                         **metrics(y[te], persist + ridge_nested(a, dy[trc], b, clusters[trc], k_inner(trc), ZERO_ALPHAS)[0])})
        else:
            rows.append({"setting": "B_nowcast", "T": T, "model": "persistence+image_change", "r2": np.nan,
                         "rmse": np.nan, "mae": np.nan, "note": "no earlier flight pair to train on"})
    R = pd.DataFrame(rows)
    pers = R[R.model == "persistence"].set_index("T").rmse
    R["skill_vs_persistence"] = np.where(R.setting == "B_nowcast", 1 - (R.rmse / R["T"].map(pers)) ** 2, np.nan)
    R.to_csv(out_dir() / "temporal_generalization.csv", index=False)
    print(R.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
