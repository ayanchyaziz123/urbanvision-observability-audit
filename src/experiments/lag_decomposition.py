"""Why do contemporaneous Census covariates beat lagged ones? Evidence, not assumption.

Candidate explanations of the gap R2(lag 0) - R2(lag 5):
  (a) shared sampling error: vintages t and t-k (k < 5) share 5-k of 5 survey years;
  (b) real change: conditions drift between survey periods;
  (c) crosswalk error: tract vintages <= 2019 are apportioned from 2010 tracts.

E1  Bound. Shared sampling error can raise R2 by at most the target's sampling-noise
    share s = mean(psi)/var(y) (it can at most "explain" the noise part of y).
    Any gap above s cannot be (a).
E2  Lag gradient. For target vintages t in {2022, 2023, 2024} (native 2020 tracts) and
    covariate vintages t-k, k = 0..9, spatial OOF R2 (leave-one-cluster-out ridge on the
    target's non-circular covariates). Overlap ov(k) = max(0, 5-k)/5 ends at k = 5 for
    every t; the crosswalk indicator xw = [t-k <= 2019] switches at a different k for
    each t. OLS across (t, k):  R2 = alpha_t + g*ov(k) + d*xw + l*k.
    g bundles (a) with same-period real information; l is real drift per year; d is the
    crosswalk penalty.
E3  Self-persistence. Observed cov(y_t, y_{t-k}) vs. the excess implied by shared
    sampling error alone, ov(k) * mean(sqrt(psi_t psi_{t-k})) (equal annual samples
    assumed). If the observed drop from k=4 to k=5 is close to the predicted shared-error
    excess, (a) is quantitatively plausible for the target itself.
Output: results/tract_audit/lag_decomposition.csv, lag_gradient.csv, lag_selfcov.csv
    python -m src.experiments.lag_decomposition
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.experiments.common import N_CLUSTERS, metrics, ridge_nested
from src.experiments.tract_framework import TARGET_CLASS, _panel, covariates
from src.experiments.common import out_dir
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from src.utils.config import load_config

warnings.filterwarnings("ignore")
T_YEARS = [2022, 2023, 2024]
KS = list(range(10))


def oof_r2(X, y, groups):
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(len(np.unique(groups))).split(X, groups=groups):
        sc = StandardScaler().fit(X[tr])
        g = groups[tr]
        pred[te] = ridge_nested(sc.transform(X[tr]), y[tr], sc.transform(X[te]), g, min(5, len(np.unique(g))))[0]
    return metrics(y, pred)["r2"]


def main():
    cfg = load_config(None)
    p, _, ncl = _panel(cfg)
    p = p[p.nta_code.isin(ncl.index)].copy()
    p["cluster"] = p.nta_code.map(ncl).astype(int)
    grad, selfc, summ = [], [], []
    for target in TARGET_CLASS:
        cov = covariates(target)
        for t in T_YEARS:
            yt = p[p.year == t].set_index("geoid")[[target, f"{target}_psi", "cluster"]].dropna(subset=[target])
            for k in KS:
                v = t - k
                if v < 2012:
                    continue
                X = p[p.year == v].set_index("geoid")[cov]
                j = yt.join(X, how="inner")
                Xm = j[cov].fillna(j[cov].median()).to_numpy()
                grad.append({"target": target, "t": t, "k": k, "vintage": v, "xw": int(v <= 2019),
                             "ov": max(0, 5 - k) / 5, "n": len(j),
                             "r2": oof_r2(Xm, j[target].to_numpy(), j.cluster.to_numpy())})
                # E3: self-covariance
                y2 = p[p.year == v].set_index("geoid")[[target, f"{target}_psi"]].dropna(subset=[target])
                jj = yt.join(y2, how="inner", rsuffix="_lag")
                a, b = jj[target], jj[f"{target}_lag"]
                selfc.append({"target": target, "t": t, "k": k, "xw": int(v <= 2019),
                              "cov_obs": float(np.cov(a, b)[0, 1]), "var_t": float(a.var()),
                              "shared_err_cov_pred": max(0, 5 - k) / 5 * float(np.sqrt(jj[f"{target}_psi"] * jj[f"{target}_psi_lag"]).replace(np.inf, np.nan).mean())})
        q = p[p.year.isin(T_YEARS)].dropna(subset=[target])
        q = q[np.isfinite(q[f"{target}_psi"])]
        s = q.groupby("year").apply(lambda g: g[f"{target}_psi"].mean() / g[target].var()).mean()
        s_med = q.groupby("year").apply(lambda g: g[f"{target}_psi"].median() / g[target].var()).mean()
        summ.append({"target": target, "class": TARGET_CLASS[target], "noise_share_s": float(s),
                     "noise_share_median_psi": float(s_med)})
    G = pd.DataFrame(grad); S = pd.DataFrame(selfc); out = out_dir(sub="tract_audit")
    G.to_csv(out / "lag_gradient.csv", index=False); S.to_csv(out / "lag_selfcov.csv", index=False)
    rows = []
    for r in summ:
        g = G[G.target == r["target"]]
        X = np.c_[pd.get_dummies(g.t).astype(float).to_numpy(), g.ov, g.xw, g.k]
        beta, *_ = np.linalg.lstsq(X, g.r2.to_numpy(), rcond=None)
        resid = g.r2.to_numpy() - X @ beta
        gap = (g[g.k == 0].r2.mean() - g[g.k == 5].r2.mean())
        sc = S[S.target == r["target"]]
        d45 = (sc[sc.k == 4].cov_obs.mean() - sc[sc.k == 5].cov_obs.mean())
        rows.append({**r, "gap_r2_lag0_minus_lag5": gap,
                     "max_gap_from_shared_error(E1)": r["noise_share_s"],
                     "gap_exceeds_bound": gap > r["noise_share_s"],
                     "g_overlap": beta[-3], "d_crosswalk": beta[-2], "l_drift_per_year": beta[-1],
                     "fit_rmse": float(np.sqrt((resid ** 2).mean())),
                     "selfcov_drop_k4_to_k5_obs": d45,
                     "selfcov_drop_k4_to_k5_pred_shared_err": float(sc[sc.k == 4].shared_err_cov_pred.mean()),
                     "var_y": float(sc[sc.k == 0].var_t.mean())})
    R = pd.DataFrame(rows); R.to_csv(out / "lag_decomposition.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.round(4).to_string(index=False))
    print(G.pivot_table(index=["target", "t"], columns="k", values="r2").round(3).to_string())


if __name__ == "__main__":
    main()
