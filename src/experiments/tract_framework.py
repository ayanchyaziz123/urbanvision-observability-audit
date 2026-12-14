"""Unified tract-level audit: which targets can frozen aerial-image encoders see?

Units: 2020 census tracts of the four study boroughs that contain >= 1 NAIP chip
(patch centroid inside the tract), for the native-2020-tract vintages paired with NAIP
flights: ACS 2021 <-> NAIP 2021, ACS 2022 <-> NAIP 2022 (primary). Tract embedding =
mean of its chips' frozen embeddings (centred per flight in-fold, PCA in-fold).

A-priori target classes (fixed before any tract-level result was computed):
  physical               log_housing_density
  physical-demographic   log_pop_density
  socioeconomic          bachelors_plus, log_median_income, poverty_rate, rent_burden_50plus

Holdouts (outer, all years of a tract together; inner CV mirrors the outer scheme):
  unit5    5-fold by tract                     (interpolation between neighbours)
  group5   5-fold by NTA (tracts of an NTA together)
  cluster  leave-one-of-10-spatial-clusters-out (same clusters as the NTA analysis)
  borough  leave-one-borough-out
Learners: year_mean; coord_knn; coord_gp (GP on unique training tract locations,
year-demeaned and averaged over years); image (ridge on PCs); coord_gp + image residual;
census (non-circular covariates for that target) and + image residual; census lag5
(vintage t-5, disjoint survey years; crosswalked) and + image residual.
Uncertainty: tract block bootstrap (B) for R2 and paired differences.
Noise ceiling: reliability = 1 - mean(psi) / var(y); R2 / reliability is reported too.

Framework indicators per target x encoder:
  R2_img            image-only R2 under each holdout
  shortcut_loss     1 - R2_img(cluster) / R2_img(unit5)   (share of apparent signal lost
                    when extrapolating to new areas; NaN if R2_img(unit5) <= 0)
  geo_gap           R2_img - R2_coord_gp, same holdout
  visual_increment  R2(coord_gp + image resid) - R2(coord_gp)  (location-independent signal)
  census_increment  R2(census + image resid) - R2(census)

Outputs: results/tract_audit/{metrics.csv, indicators.csv, oof_<target>.csv, run.json}
    python -m src.experiments.tract_framework [--targets ...] [--encoders ...] [--B 1000]
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from src.experiments.common import N_CLUSTERS, metrics, nta_bootstrap, out_dir
from src.experiments.spatial_audit import (Ctx, coord_knn, oof, residual_fusion, ridge_on, year_mean,
                                           _year_demean)
from src.utils.config import get_path, load_config

warnings.filterwarnings("ignore")

TARGET_CLASS = {"log_housing_density": "physical", "log_pop_density": "physical-demographic",
                "bachelors_plus": "socioeconomic", "log_median_income": "socioeconomic",
                "poverty_rate": "socioeconomic", "rent_burden_50plus": "socioeconomic"}
EMB = {"dinov2-small": "naip_dinov2-small", "clip": "naip_clip", "resnet50": "naip_resnet50", "satlas": "naip_satlas"}

# Covariate pool and mechanically linked groups (excluded per target).
POOL = ["vacancy_rate", "renter_share", "unemployment_rate", "transit_commute_rate", "renter_severe_crowding_rate",
        "log_median_income", "log_renter_median_income", "log_median_gross_rent", "log_median_contract_rent",
        "gini_coefficient", "rent_to_income", "poverty_rate", "bachelors_plus", "log_housing_density", "log_pop_density"]
G_INCOME = {"log_median_income", "log_renter_median_income", "rent_to_income", "poverty_rate", "gini_coefficient"}
G_RENT = {"log_median_gross_rent", "log_median_contract_rent", "rent_to_income"}
G_DENS = {"log_housing_density", "log_pop_density"}
EXCLUDE = {"log_housing_density": G_DENS, "log_pop_density": G_DENS, "log_median_income": G_INCOME,
           "poverty_rate": G_INCOME, "bachelors_plus": {"bachelors_plus"}, "rent_burden_50plus": G_INCOME | G_RENT}


def covariates(target: str) -> list[str]:
    return [c for c in POOL if c not in EXCLUDE[target] and c != target]


@dataclass
class TData:
    d: pd.DataFrame
    img: np.ndarray
    census: pd.DataFrame
    census_lag5: pd.DataFrame
    W: np.ndarray
    ntas: list           # sorted unit ids (name kept for shared code)


_CACHE: dict = {}


def _panel(cfg):
    if "panel" not in _CACHE:
        proc = get_path(cfg, "processed")
        p = pd.read_csv(proc / "tract_panel.csv", dtype={"geoid": str})
        pt = pd.read_csv(proc / "patch_tract.csv", dtype={"geoid": str}).dropna()
        nta = pd.read_csv(proc / "nta_acs_panel.csv")[["nta_code"]].drop_duplicates()
        from src.experiments.common import load  # noqa: PLC0415
        cl = load(cfg=cfg).d.drop_duplicates("nta_code").set_index("nta_code").cluster   # NTA clusters
        _CACHE.update(panel=p, pt=pt, ntas=set(nta.nta_code), nta_cluster=cl)
    return _CACHE["panel"], _CACHE["pt"], _CACHE["nta_cluster"]


def _embeddings(cfg, emb):
    key = ("emb", emb)
    if key not in _CACHE:
        z = np.load(get_path(cfg, "processed") / "embeddings" / f"{EMB[emb]}.npz", allow_pickle=True)
        X = np.hstack([z["cls"], z["mean"]]) if "cls" in z.files else z["feat"]
        _, pt, _ = _panel(cfg)
        E = pd.DataFrame(X.astype(np.float32))
        E["patch_id"], E["vintage"] = z["patch_id"], z["year"].astype(int)
        E = E.merge(pt, on="patch_id", how="inner")
        n = E.groupby(["geoid", "vintage"]).size().rename("n_chips")
        E = E.drop(columns="patch_id").groupby(["geoid", "vintage"]).mean()
        _CACHE[key] = (E, n)
    return _CACHE[key]


def _tract_W(cfg, units):
    key = ("W", tuple(units))
    if key not in _CACHE:
        import geopandas as gpd  # noqa: PLC0415
        from libpysal.weights import Queen  # noqa: PLC0415
        t = gpd.read_file(get_path(cfg, "boundaries") / "tracts2020.geojson")
        t = t.set_index("geoid").loc[list(units)].reset_index()
        w = Queen.from_dataframe(t, use_index=False, silence_warnings=True)
        W = np.zeros((len(units), len(units)))
        for i, nb in w.neighbors.items():
            W[i, nb] = 1
        rs = W.sum(1, keepdims=True)
        _CACHE[key] = W / np.where(rs == 0, 1, rs)
    return _CACHE[key]


def load_tract(target: str, emb: str = "dinov2-small", years=(2021, 2022), cfg=None, min_chips: int = 1) -> TData:
    cfg = cfg or load_config(None)
    p, _, ncl = _panel(cfg)
    E, n = _embeddings(cfg, emb)
    d = p[p.year.isin(years)][["geoid", "year", "nta_code", "borough", "x_km", "y_km", "crosswalked",
                               target, f"{target}_psi"]].dropna(subset=[target])
    d = d.rename(columns={"year": "vintage", target: "y", f"{target}_psi": "psi", "x_km": "x", "y_km": "y_coord"})
    d = d.merge(n.reset_index(), left_on=["geoid", "vintage"], right_on=["geoid", "vintage"], how="inner")
    d = d[(d.n_chips >= min_chips) & d.nta_code.isin(ncl.index)]
    d["psi"] = d.psi.replace([np.inf, -np.inf], np.nan)
    d["psi"] = d.psi.fillna(d.psi.median())          # rare zero-count tracts: median sampling variance
    d["cluster"] = d.nta_code.map(ncl).astype(int)
    d["unit"], d["group"] = d.geoid, d.nta_code
    d = d.sort_values(["vintage", "geoid"]).reset_index(drop=True)
    img = E.loc[list(zip(d.geoid, d.vintage))].to_numpy(np.float64)
    cols = POOL
    cen = d[["geoid", "vintage"]].merge(p.rename(columns={"year": "vintage"})[["geoid", "vintage"] + cols],
                                        on=["geoid", "vintage"], how="left")
    lag = d[["geoid", "vintage"]].assign(v5=d.vintage - 5).merge(
        p.rename(columns={"year": "v5"})[["geoid", "v5"] + cols], on=["geoid", "v5"], how="left")
    units = sorted(d.geoid.unique())
    return TData(d=d, img=img, census=cen[cols].reset_index(drop=True), census_lag5=lag[cols].reset_index(drop=True),
                 W=_tract_W(cfg, units), ntas=units)


def coord_gp_tract(c: Ctx):
    """GP on unique training tract locations (year-demeaned target averaged over years)."""
    def f(tr, te):
        mu = _year_demean(c, tr)
        r = pd.Series(c.y[tr] - mu(tr)).groupby(c.d.unit.to_numpy()[tr]).mean()
        loc = c.d.drop_duplicates("unit").set_index("unit")[["x", "y_coord"]].loc[r.index].to_numpy()
        k = ConstantKernel(r.var(), (1e-6, 10)) * RBF(2.0, (0.1, 50)) + WhiteKernel(r.var() / 2, (1e-7, 10))
        # kernel hyper-parameters by marginal likelihood on a fixed 400-location subsample of
        # the training fold (speed), then a fixed-kernel fit on all training locations
        sub = np.random.default_rng(0).choice(len(r), min(400, len(r)), replace=False)
        k = GaussianProcessRegressor(k, random_state=0).fit(loc[sub], r.to_numpy()[sub]).kernel_
        gp = GaussianProcessRegressor(k, optimizer=None).fit(loc, r.to_numpy())
        return mu(te) + gp.predict(c.xy[te])
    return f


def run_target(target, encoders, schemes, B, cfg, log):
    rows, preds_all = [], {}
    base_D = load_tract(target, encoders[0], cfg=cfg)
    c0 = Ctx(base_D)
    cov = covariates(target)
    rel = 1 - c0.d.psi.mean() / c0.y.var()
    log["targets"][target] = {"n_rows": len(c0.y), "n_tracts": int(c0.d.unit.nunique()), "reliability": float(rel),
                              "covariates": cov, "class": TARGET_CLASS[target]}
    gp = coord_gp_tract(c0)
    nonimg = {"year_mean": year_mean(c0), "coord_knn": coord_knn(c0), "coord_gp": gp,
              "census": ridge_on(c0, ["tab"], cov), "census_lag5": ridge_on(c0, ["tab"], cov, lag=True)}
    for scheme in schemes:
        P = {}
        t0 = time.time()
        for nm, fn in nonimg.items():
            if nm.startswith("census") and scheme not in ("cluster", "unit5"):
                continue
            P[nm] = oof(c0, fn, scheme)
        for enc in encoders:
            D = load_tract(target, enc, cfg=cfg)
            assert (D.d.geoid.to_numpy() == c0.d.unit.to_numpy()).all()
            c = Ctx(D)
            P[f"image|{enc}"] = oof(c, ridge_on(c, ["img"]), scheme)
            P[f"coord_gp+image_resid|{enc}"] = oof(c, residual_fusion(c, coord_gp_tract(c)), scheme)
            if scheme in ("cluster", "unit5"):
                P[f"census+image_resid|{enc}"] = oof(c, residual_fusion(c, ridge_on(c, ["tab"], cov)), scheme)
                P[f"census_lag5+image_resid|{enc}"] = oof(c, residual_fusion(c, ridge_on(c, ["tab"], cov, lag=True)), scheme)
        pairs = [(k, "coord_gp") for k in P if k.startswith(("image|", "coord_gp+image"))]
        pairs += [(k, "census") for k in P if k.startswith("census+image")]
        pairs += [(k, "census_lag5") for k in P if k.startswith("census_lag5+image")]
        bs = nta_bootstrap(c0.d, P, pairs, B=B)
        rows.append(bs[bs.metric == "r2"].assign(target=target, scheme=scheme))
        preds_all[scheme] = P
        print(f"{target:20s} {scheme:8s} " + " ".join(f"{k.split('|')[-1] if '|' in k else k}:{metrics(c0.y, v)['r2']:+.2f}"
                                                         for k, v in P.items() if k.startswith(("image", "coord_gp", "census"))
                                                         and "resid" not in k) + f"  ({time.time()-t0:.0f}s)", flush=True)
    out = out_dir(sub="tract_audit")
    pd.concat({s: pd.DataFrame(P) for s, P in preds_all.items()}, names=["scheme", "row"]).reset_index().merge(
        c0.d[["unit", "vintage", "y", "psi"]].reset_index().rename(columns={"index": "row"}), on="row"
    ).to_csv(out / f"oof_{target}.csv", index=False)
    return pd.concat(rows), rel


def indicators(M: pd.DataFrame, rel: dict) -> pd.DataFrame:
    est = M.set_index(["target", "scheme", "what"]).est
    out = []
    for (t, enc) in {(t, w.split("|")[1]) for t, w in zip(M.target, M.what) if w.startswith("image|") and " - " not in w}:
        g = lambda s, w: est.get((t, s, w), np.nan)  # noqa: E731
        r_u, r_c = g("unit5", f"image|{enc}"), g("cluster", f"image|{enc}")
        out.append({"target": t, "class": TARGET_CLASS[t], "encoder": enc, "reliability": rel[t],
                    **{f"R2_img_{s}": g(s, f"image|{enc}") for s in ["unit5", "group5", "cluster", "borough"]},
                    **{f"R2_coord_{s}": g(s, "coord_gp") for s in ["unit5", "group5", "cluster", "borough"]},
                    "R2_img_cluster_noise_adj": r_c / rel[t],
                    "shortcut_loss": (1 - r_c / r_u) if r_u > 0 else np.nan,
                    **{f"geo_gap_{s}": g(s, f"image|{enc} - coord_gp") for s in ["unit5", "cluster"]},
                    **{f"visual_increment_{s}": g(s, f"coord_gp+image_resid|{enc} - coord_gp") for s in ["unit5", "cluster"]},
                    "R2_census_cluster": g("cluster", "census"),
                    "census_increment_cluster": g("cluster", f"census+image_resid|{enc} - census"),
                    "census_lag5_increment_cluster": g("cluster", f"census_lag5+image_resid|{enc} - census_lag5")})
    return pd.DataFrame(out).sort_values(["class", "target", "encoder"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", nargs="+", default=list(TARGET_CLASS))
    ap.add_argument("--encoders", nargs="+", default=list(EMB))
    ap.add_argument("--schemes", nargs="+", default=["unit5", "group5", "cluster", "borough"])
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--tag", default="", help="suffix for metrics/indicators/run files (parallel runs)")
    a = ap.parse_args(argv)
    cfg = load_config(None)
    log = {"targets": {}, "encoders": a.encoders, "schemes": a.schemes, "B": a.B, "n_clusters": N_CLUSTERS}
    t0 = time.time(); allM, rel = [], {}
    out = out_dir(sub="tract_audit")
    for t in a.targets:
        M, rel[t] = run_target(t, a.encoders, a.schemes, a.B, cfg, log)
        allM.append(M)
        pd.concat(allM).to_csv(out / f"metrics{a.tag}.csv", index=False)          # checkpoint after every target
    M = pd.concat(allM)
    I = indicators(M, rel); I.to_csv(out / f"indicators{a.tag}.csv", index=False)
    log["seconds"] = round(time.time() - t0)
    (out / f"run{a.tag}.json").write_text(json.dumps(log, indent=2))
    print(I.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
