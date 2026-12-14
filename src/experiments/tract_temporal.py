"""Tract-level temporal validation: does the image -> target mapping transfer to a later
flight and survey period, in places never seen in training?

Train: NAIP 2017 + 2019 chips with ACS 2017 + 2019 labels (crosswalked to 2020 tracts).
Test:  NAIP 2021 and 2022 with native ACS 2021 / 2022 labels, tracts in the held-out
       spatial cluster only (leave-one-cluster-out x later period).
ACS 2017 (2013-17) and 2022 (2018-22) do not overlap; 2019 vs 2021/2022 overlap 2-3 years.
Image embeddings are centred per flight with that flight's own label-free mean
(available at prediction time), then standardised + PCA fitted on the training rows.
Baselines: training mean, coordinate GP, census covariates of the latest vintage
available at the end of the test year (t-1; non-circular set), image ridge.
Output: results/tract_audit/temporal.csv
    python -m src.experiments.tract_temporal
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.experiments.common import N_PCA, metrics, out_dir, outer_folds, ridge_nested
from src.experiments.tract_framework import EMB, TARGET_CLASS, _panel, covariates, load_tract, coord_gp_tract
from src.experiments.spatial_audit import Ctx
from src.utils.config import load_config

warnings.filterwarnings("ignore")
TRAIN, TEST = (2017, 2019), (2021, 2022)


def main():
    cfg = load_config(None)
    p, _, _ = _panel(cfg)
    rows = []
    for target in TARGET_CLASS:
        cov = covariates(target)
        for enc in EMB:
            D = load_tract(target, enc, years=TRAIN + TEST, cfg=cfg)
            d, y, yr = D.d, D.d.y.to_numpy(), D.d.vintage.to_numpy()
            X = D.img.copy()
            for t in np.unique(yr):
                X[yr == t] -= X[yr == t].mean(0)            # label-free per-flight centring
            lag1 = d[["geoid", "vintage"]].assign(v=d.vintage - 1).merge(
                p.rename(columns={"year": "v"})[["geoid", "v"] + cov], on=["geoid", "v"], how="left")[cov]
            c = Ctx(D)
            P = {k: np.full(len(y), np.nan) for k in ["train_mean", "coord_gp", "census_t-1", "image"]}
            for otr, ote in outer_folds(d, "cluster"):
                tr = otr[np.isin(yr[otr], TRAIN)]; te = ote[np.isin(yr[ote], TEST)]
                g = d.cluster.to_numpy()[tr]; k = min(5, len(np.unique(g)))
                P["train_mean"][te] = y[tr].mean()
                if enc == "dinov2-small":
                    P["coord_gp"][te] = coord_gp_tract(c)(tr, te)
                    med = lag1.iloc[tr].median()
                    sc = StandardScaler().fit(lag1.iloc[tr].fillna(med))
                    P["census_t-1"][te] = ridge_nested(sc.transform(lag1.iloc[tr].fillna(med)), y[tr],
                                                       sc.transform(lag1.iloc[te].fillna(med)), g, k)[0]
                sc = StandardScaler().fit(X[tr]); pca = PCA(min(N_PCA, len(tr) - 1), random_state=0).fit(sc.transform(X[tr]))
                P["image"][te] = ridge_nested(pca.transform(sc.transform(X[tr])), y[tr], pca.transform(sc.transform(X[te])), g, k)[0]
            te_all = np.isin(yr, TEST)
            for nm, pr in P.items():
                if np.isnan(pr[te_all]).all():
                    continue
                for t in TEST + ("pooled",):
                    m = te_all & ((yr == t) if t != "pooled" else True)
                    rows.append({"target": target, "class": TARGET_CLASS[target], "encoder": enc if nm == "image" else "-",
                                 "model": nm, "test": t, **metrics(y[m], pr[m])})
            print(target, enc, {nm: round(metrics(y[te_all], pr[te_all])["r2"], 3) for nm, pr in P.items()
                                if not np.isnan(pr[te_all]).all()}, flush=True)
    R = pd.DataFrame(rows).drop_duplicates(["target", "encoder", "model", "test"])
    R.to_csv(out_dir(sub="tract_audit") / "temporal.csv", index=False)
    print(R[R.test == "pooled"].pivot_table(index="target", columns=["model", "encoder"], values="r2").round(3).to_string())


if __name__ == "__main__":
    main()
