"""Temporal visual change feasibility: does DINOv2-measured physical change of NTAs
coincide with, or precede, changes in housing, population, income, rent, rent burden?

Visual change (patch level): cosine distance between the same 224-px patch in two NAIP
flights, after per-flight centring and a global per-dimension scale (removes the
flight-wide radiometric/seasonal offset, audit B7). Acquisition nuisance is then removed
per flight pair by regressing the patch distance on |d mean_rgb|, |d mean_nir|,
|d NIR/RGB| (vegetation/phenology proxy), min valid_frac and land_frac; the residual is
"adjusted change". NTA change = mean adjusted change over its patches.

Outcomes (NTA): ACS changes between NON-overlapping 5-year vintages (2017 vs 2022:
2013-17 vs 2018-22; 2019 vs 2024: 2015-19 vs 2020-24) and Zillow ZORI (market rent,
not a survey) log changes.
  concurrent: visual 2017->2022  vs  outcome 2017->2022
  leading:    visual 2017->2019  vs  outcome 2019->2024, controlling for the outcome's
              own prior change (2012->2017 ACS; 2015->2017 ZORI) and baseline level
Inference: OLS with borough fixed effects; p-values from 1999 within-borough permutations
of the visual-change variable; Benjamini-Hochberg across outcomes; Moran's I of
residuals on the contiguity graph.

Outputs: results/temporal_change/{nta_change.csv, associations.csv, feasibility.json}
    python -m src.experiments.temporal_change_feasibility
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from src.evaluation.evaluate import morans_i, weights
from src.experiments.vismismatch_feasibility import bh
from src.utils.config import get_path, load_config

PAIRS = [(2017, 2019), (2019, 2021), (2021, 2022), (2017, 2022), (2017, 2021), (2019, 2022)]
rng = np.random.default_rng(0)


def patch_change(cfg):
    proc = get_path(cfg, "processed")
    z = np.load(proc / "embeddings" / "naip_dinov2-small.npz", allow_pickle=True)
    X = np.hstack([z["cls"], z["mean"]]).astype(np.float64)
    yr = z["year"].astype(int)
    for t in np.unique(yr):
        X[yr == t] -= X[yr == t].mean(0)
    X /= X.std(0)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    E = pd.DataFrame({"year": yr, "patch_id": z["patch_id"], "nta_code": z["nta_code"], "i": np.arange(len(yr))})
    q = pd.read_csv(proc / "naip_chip_quality.csv")
    q["veg"] = q.mean_nir / q.mean_rgb
    E = E.merge(q[["year", "patch_id", "acquisition_date", "valid_frac", "mean_rgb", "mean_nir", "veg", "land_frac"]],
                on=["year", "patch_id"], how="left")
    out, nuis = [], {}
    for a, b in PAIRS:
        A = E[E.year == a].set_index("patch_id"); B = E[E.year == b].set_index("patch_id")
        ids = A.index.intersection(B.index)
        A, B = A.loc[ids], B.loc[ids]
        dist = 1 - (X[A.i.to_numpy()] * X[B.i.to_numpy()]).sum(1)
        N = np.c_[np.ones(len(ids)), (A.mean_rgb - B.mean_rgb).abs(), (A.mean_nir - B.mean_nir).abs(),
                  (A.veg - B.veg).abs(), np.minimum(A.valid_frac, B.valid_frac), A.land_frac.fillna(1)]
        beta = np.linalg.lstsq(N, dist, rcond=None)[0]
        res = dist - N @ beta + dist.mean()
        nuis[f"{a}->{b}"] = {"r2_nuisance": float(1 - res.var() / dist.var()), "mean_dist": float(dist.mean()),
                             "months": sorted({str(d)[:7] for d in pd.concat([A.acquisition_date, B.acquisition_date]).unique()})}
        out.append(pd.DataFrame({"pair": f"{a}->{b}", "patch_id": ids, "nta_code": A.nta_code.to_numpy(),
                                 "raw": dist, "adj": res}))
    return pd.concat(out), nuis


def main():
    cfg = load_config(None)
    proc = get_path(cfg, "processed")
    out = proc.parents[1] / "results" / "temporal_change"; out.mkdir(parents=True, exist_ok=True)
    pc, nuis = patch_change(cfg)

    # NTA aggregation + split-half reliability (even vs odd patch index)
    pc["half"] = pc.patch_id.str[-2:].astype(int) % 2
    nta = pc.groupby(["pair", "nta_code"]).adj.mean().unstack(0)
    rel = {}
    for pr in nta.columns:
        h = pc[pc.pair == pr].groupby(["nta_code", "half"]).adj.mean().unstack()
        r = h[0].corr(h[1]); rel[pr] = float(2 * r / (1 + r))
    # does change accumulate with time span? (2017->2022 vs 2017->2019, both summer flights)
    accum = {pr: float(pc[pc.pair == pr].raw.mean()) for pr in nta.columns}

    p = pd.read_csv(proc / "nta_acs_panel.csv").set_index(["nta_code", "vintage"])
    p["log_units"] = np.log(p.total_housing_units); p["log_pop"] = np.log(p.population)
    p["log_rent"] = np.log(p.median_gross_rent_wavg); p["log_inc"] = np.log(p.renter_median_income_wavg)
    p["burden"] = p.rent_burden_50plus_pct; p["renter_share_"] = p.renter_share
    zo = pd.read_csv(proc / "nta_zori_year.csv").set_index(["nta_code", "year"]).zori
    ntas = nta.index.tolist()
    boro = p.reset_index().drop_duplicates("nta_code").set_index("nta_code").borough.loc[ntas]
    W = weights(cfg, ntas)

    def acs_d(v, a, b):
        return p[v].xs(b, level=1).reindex(ntas) - p[v].xs(a, level=1).reindex(ntas)

    def zo_d(a, b):
        return np.log(zo.xs(b, level=1).reindex(ntas)) - np.log(zo.xs(a, level=1).reindex(ntas))

    # reliability of ACS changes from MOEs (non-overlapping vintages: independent errors)
    def rel_acs(v_count, a, b):
        x1, x2 = p[v_count].xs(a, level=1).reindex(ntas), p[v_count].xs(b, level=1).reindex(ntas)
        m1, m2 = p[v_count + "_moe"].xs(a, level=1).reindex(ntas), p[v_count + "_moe"].xs(b, level=1).reindex(ntas)
        d = np.log(x2) - np.log(x1)
        se2 = (m1 / 1.645 / x1) ** 2 + (m2 / 1.645 / x2) ** 2
        return float(1 - se2.mean() / d.var())
    noise = {"log_units_17_22": rel_acs("total_housing_units", 2017, 2022),
             "log_pop_17_22": rel_acs("population", 2017, 2022)}
    bur = p.rent_burden_50plus_pct_moe
    d_b = acs_d("burden", 2017, 2022)
    noise["burden_17_22"] = float(1 - (((bur.xs(2017, level=1) / 1.645) ** 2 + (bur.xs(2022, level=1) / 1.645) ** 2).reindex(ntas)).mean() / d_b.var())

    specs = []
    for v in ["log_units", "log_pop", "log_rent", "log_inc", "burden", "renter_share_"]:
        specs.append(("concurrent", v, nta["2017->2022"], acs_d(v, 2017, 2022), [p[v].xs(2017, level=1).reindex(ntas)]))
        specs.append(("leading", v, nta["2017->2019"], acs_d(v, 2019, 2024),
                      [p[v].xs(2019, level=1).reindex(ntas), acs_d(v, 2012, 2017)]))
    specs.append(("concurrent", "log_zori", nta["2017->2022"], zo_d(2017, 2022), [np.log(zo.xs(2017, level=1).reindex(ntas))]))
    specs.append(("leading", "log_zori", nta["2017->2019"], zo_d(2019, 2024),
                  [np.log(zo.xs(2019, level=1).reindex(ntas)), zo_d(2015, 2017)]))

    bd = pd.get_dummies(boro, drop_first=True).astype(float).to_numpy()
    rows = []
    for kind, v, x, yv, ctrls in specs:
        df = pd.concat([x.rename("x"), yv.rename("y")] + [c.rename(f"c{i}") for i, c in enumerate(ctrls)], axis=1)
        ok = df.notna().all(1).to_numpy()
        d = df[ok]; B = bd[ok]
        xs = ((d.x - d.x.mean()) / d.x.std()).to_numpy()
        ys = ((d.y - d.y.mean()) / d.y.std()).to_numpy()
        C = np.c_[np.ones(ok.sum()), B, d[[c for c in d if c.startswith("c")]].pipe(lambda m: (m - m.mean()) / m.std()).to_numpy()]

        def coef(xv):
            Z = np.c_[xv, C]; return np.linalg.lstsq(Z, ys, rcond=None)[0][0]
        b = coef(xs)
        bo = boro[ok].to_numpy()
        perm = []
        for _ in range(1999):
            xp = xs.copy()
            for g in np.unique(bo):
                m = bo == g; xp[m] = rng.permutation(xp[m])
            perm.append(coef(xp))
        pv = (1 + (np.abs(perm) >= abs(b)).sum()) / 2000
        Z = np.c_[xs, C]; resid = ys - Z @ np.linalg.lstsq(Z, ys, rcond=None)[0]
        idx = np.where(ok)[0]; Wk = W[np.ix_(idx, idx)]; rs = Wk.sum(1, keepdims=True); Wk = Wk / np.where(rs == 0, 1, rs)
        mi, mp = morans_i(resid, Wk, n_perm=499)
        rows.append({"kind": kind, "outcome": v, "n": int(ok.sum()), "beta_std": float(b), "p_perm_within_borough": float(pv),
                     "spearman_raw": float(stats.spearmanr(d.x, d.y)[0]), "resid_morans_i": mi, "resid_morans_p": mp})
    A = pd.DataFrame(rows); A["q_bh"] = bh(A.p_perm_within_borough)
    A.to_csv(out / "associations.csv", index=False)
    nta.to_csv(out / "nta_change.csv")

    names = p.reset_index().drop_duplicates("nta_code").set_index("nta_code").nta_name
    top = nta["2017->2022"].sort_values(ascending=False)
    res = {"nuisance_by_pair": nuis, "split_half_reliability": rel, "mean_raw_distance_by_pair": accum,
           "acs_change_reliability": noise,
           "top10_change_17_22": [f"{names[k]} ({boro[k]})" for k in top.index[:10]],
           "bottom5_change_17_22": [f"{names[k]} ({boro[k]})" for k in top.index[-5:]],
           "corr_change_17_19_vs_19_22": float(nta["2017->2019"].corr(nta["2019->2022"], method="spearman"))}
    (out / "feasibility.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2)); print(A.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
