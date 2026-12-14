"""Shared data, folds and estimators for the level-estimation audit (src/experiments).

Unit of analysis: residential NTA x ACS vintage t for the NAIP years t in {2017, 2019,
2021, 2022}; image year t is paired with ACS 5-year vintage t (survey years t-4..t).
Target: rent_burden_50plus_pct (fraction). Sampling variance psi = (MOE / 1.645)^2.

Leakage rules followed everywhere:
  * every outer fold holds out whole NTAs (all years of an NTA together);
  * image embeddings are centred per NAIP year with TRAINING-fold means only, then
    standardised and reduced by PCA fitted on the training fold only;
  * hyper-parameters (ridge alpha, kNN k, ...) are chosen by an inner GroupKFold
    on the training fold whose groups are spatial clusters (nested spatial CV);
  * Census covariates come either from the same vintage ("contemporaneous": they share
    sampling error with the target) or from vintage t-5 ("lag5": ACS survey years
    t-9..t-5, disjoint from the target's t-4..t, hence independent sampling error).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from src.utils.config import get_path, load_config

NAIP_YEARS = [2017, 2019, 2021, 2022]
TARGET = "rent_burden_50plus_pct"
ALPHAS = np.logspace(-2, 5, 22)
N_CLUSTERS = 10
N_PCA = 64

# Census covariate groups (all derived in src/preprocessing/build_panel.add_rates).
# rent_burden_30plus_pct and rent_burden_50plus_pct_computed are never used: they
# contain the target's numerator.
BASE = ["vacancy_rate", "renter_share", "unemployment_rate", "transit_commute_rate",
        "renter_severe_crowding_rate"]
INCOME = ["log_median_hh_income", "log_renter_median_income", "gini_coefficient_wavg",
          "renter_income_ratio"]
RENT = ["log_median_gross_rent", "log_median_contract_rent"]
RENT_X_INCOME = ["rent_to_income"]          # 12*rent/renter income: removed with either group
CENSUS_SETS = {
    "full": BASE + INCOME + RENT + RENT_X_INCOME,
    "no_income": BASE + RENT,
    "no_rent": BASE + INCOME,
    "no_income_no_rent": BASE,
}


@dataclass
class Data:
    d: pd.DataFrame          # one row per (nta_code, vintage): y, psi, borough, cluster, x, y_coord
    img: np.ndarray          # (n, 768) raw NTA-mean embeddings (NOT centred)
    census: pd.DataFrame     # contemporaneous covariates (all groups), aligned with d
    census_lag5: pd.DataFrame
    W: np.ndarray            # row-standardised contiguity weights over d.nta_code unique (sorted)
    ntas: list[str]


def _census_frame(p: pd.DataFrame) -> pd.DataFrame:
    c = p.copy()
    c["log_median_hh_income"] = np.log(c["median_hh_income_wavg"])
    c["log_renter_median_income"] = np.log(c["renter_median_income_wavg"])
    c["log_median_gross_rent"] = np.log(c["median_gross_rent_wavg"])
    c["log_median_contract_rent"] = np.log(c["median_contract_rent_wavg"])
    return c[["nta_code", "vintage"] + CENSUS_SETS["full"]]


def load(emb: str = "naip_dinov2-small", cfg: dict | None = None) -> Data:
    cfg = cfg or load_config(None)
    proc = get_path(cfg, "processed")
    p = pd.read_csv(proc / "nta_acs_panel.csv")
    z = np.load(proc / "embeddings" / f"{emb}.npz", allow_pickle=True)
    X = np.hstack([z["cls"], z["mean"]]).astype(np.float64) if "cls" in z.files else z["feat"].astype(np.float64)
    E = pd.DataFrame(X)
    E["nta_code"], E["vintage"] = z["nta_code"], z["year"].astype(int)
    E = E.groupby(["nta_code", "vintage"]).mean().reset_index()

    d = p[["nta_code", "vintage", "borough", TARGET, "rent_burden_50plus_pct_moe", "renter_hh_total"]]
    d = d[d.vintage.isin(NAIP_YEARS) & (d.renter_hh_total > 0)].dropna(subset=[TARGET])
    d = d.merge(E[["nta_code", "vintage"]], on=["nta_code", "vintage"])
    d = d.sort_values(["vintage", "nta_code"]).reset_index(drop=True)
    d = d.rename(columns={TARGET: "y"})
    d["psi"] = (d["rent_burden_50plus_pct_moe"] / 1.645) ** 2

    # geometry: NTA centroids (EPSG:2263, feet -> km) and spatial clusters
    import geopandas as gpd  # noqa: PLC0415
    g = gpd.read_file(get_path(cfg, "raw") / "boundaries" / "nta2020.geojson").to_crs(2263)
    cent = g.set_index("nta2020").geometry.centroid
    ntas = sorted(d.nta_code.unique())
    xy = np.c_[cent.loc[ntas].x, cent.loc[ntas].y] * 0.0003048
    lab = KMeans(N_CLUSTERS, n_init=20, random_state=0).fit_predict(xy)
    geo = pd.DataFrame({"nta_code": ntas, "x": xy[:, 0], "y_coord": xy[:, 1], "cluster": lab})
    d = d.merge(geo, on="nta_code", how="left")
    d["unit"] = d["nta_code"]; d["group"] = d["nta_code"]

    img = d[["nta_code", "vintage"]].merge(E, on=["nta_code", "vintage"], how="left")
    img = img.drop(columns=["nta_code", "vintage"]).to_numpy(np.float64)

    cf = _census_frame(p)
    census = d[["nta_code", "vintage"]].merge(cf, on=["nta_code", "vintage"], how="left")
    lag = d[["nta_code", "vintage"]].assign(v5=d.vintage - 5)
    census_lag5 = lag.merge(cf.rename(columns={"vintage": "v5"}), on=["nta_code", "v5"], how="left")
    from src.evaluation.evaluate import weights  # noqa: PLC0415
    return Data(d=d, img=img,
                census=census[CENSUS_SETS["full"]].reset_index(drop=True),
                census_lag5=census_lag5[CENSUS_SETS["full"]].reset_index(drop=True),
                W=weights(cfg, ntas), ntas=ntas)


# ----------------------------------------------------------------------------- folds
def unit_ids(d: pd.DataFrame) -> pd.Series:
    """Unit of analysis (NTA code or tract GEOID); older frames only carry nta_code."""
    return d["unit"] if "unit" in d else d["nta_code"]


def outer_folds(d: pd.DataFrame, scheme: str):
    """Yield (train_idx, test_idx). All years of a unit are always on the same side.
    Schemes: nta5/unit5 (5-fold by unit), group5 (5-fold by d.group, e.g. tracts of
    the same NTA together), cluster (leave-one-spatial-cluster-out), borough."""
    if scheme in ("nta5", "unit5"):
        g, k = unit_ids(d), 5
    elif scheme == "group5":
        g, k = d["group"], 5
    elif scheme == "cluster":
        g, k = d.cluster, d.cluster.nunique()
    elif scheme == "borough":
        g, k = d.borough, d.borough.nunique()
    else:
        raise ValueError(scheme)
    yield from GroupKFold(k).split(d, groups=g)


INNER = {"mode": "cluster"}   # set by the outer scheme: inner CV mirrors the outer holdout


def inner_groups(d: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Inner CV groups mirror the outer scheme: NTAs for the nta5 scheme; otherwise spatial
    clusters when at least 3 are present in the training fold, else NTAs."""
    if INNER["mode"] == "cluster" and d.cluster.nunique() >= 3:
        return d.cluster.to_numpy(), min(5, d.cluster.nunique())
    if INNER["mode"] == "group" and d["group"].nunique() >= 3:
        return d["group"].to_numpy(), min(5, d["group"].nunique())
    u = unit_ids(d)
    return u.to_numpy(), min(5, u.nunique())


# ---------------------------------------------------------------------- featurisers
class ImageFeat:
    """Per-year centring with training means -> standardise -> PCA, all fitted on train."""

    def __init__(self, n_pca: int = N_PCA):
        self.n_pca = n_pca

    def fit(self, X, years):
        self.mu = {t: X[years == t].mean(0) for t in np.unique(years)}
        self.glob = X.mean(0)
        Xc = self._centre(X, years)
        self.sc = StandardScaler().fit(Xc)
        k = min(self.n_pca, Xc.shape[0] - 1, Xc.shape[1])
        self.pca = PCA(k, random_state=0).fit(self.sc.transform(Xc))
        return self

    def _centre(self, X, years):
        out = X.copy()
        for t in np.unique(years):
            out[years == t] -= self.mu.get(t, self.glob)
        return out

    def transform(self, X, years):
        return self.pca.transform(self.sc.transform(self._centre(X, years)))


class TabFeat:
    """Median imputation + standardisation (train statistics), plus year dummies."""

    def __init__(self, cols, add_year=True):
        self.cols, self.add_year = cols, add_year

    def fit(self, T: pd.DataFrame, years):
        self.med = T[self.cols].median()
        self.sc = StandardScaler().fit(T[self.cols].fillna(self.med)) if self.cols else None
        self.years = sorted(np.unique(years))
        return self

    def transform(self, T, years):
        parts = [self.sc.transform(T[self.cols].fillna(self.med))] if self.cols else []
        if self.add_year:
            parts.append(np.stack([(years == t).astype(float) for t in self.years[1:]], 1)
                         if len(self.years) > 1 else np.zeros((len(years), 0)))
        return np.hstack(parts) if parts else np.zeros((len(years), 0))


def year_dummies(years, ref_years):
    return np.stack([(years == t).astype(float) for t in sorted(ref_years)[1:]], 1)


# ------------------------------------------------------------------------ estimators
def select_alpha(X, y, groups, n_splits, alphas=ALPHAS):
    """Ridge alpha by inner GroupKFold MSE (nested spatial CV)."""
    best, best_a = np.inf, alphas[-1]
    folds = list(GroupKFold(n_splits).split(X, groups=groups))
    for a in alphas:
        err = 0.0
        for tr, va in folds:
            m = Ridge(alpha=a).fit(X[tr], y[tr])
            err += ((y[va] - m.predict(X[va])) ** 2).sum()
        if err < best:
            best, best_a = err, a
    return best_a


def ridge_nested(Xtr, ytr, Xte, groups, n_splits, alphas=ALPHAS):
    a = select_alpha(Xtr, ytr, groups, n_splits, alphas)
    m = Ridge(alpha=a).fit(Xtr, ytr)
    return m.predict(Xte), a


def knn_nested(XYtr, ytr, XYte, groups, n_splits, ks=(3, 5, 8, 12, 20)):
    best, best_k = np.inf, ks[0]
    folds = list(GroupKFold(n_splits).split(XYtr, groups=groups))
    for k in ks:
        err = 0.0
        for tr, va in folds:
            kk = min(k, len(tr))
            m = KNeighborsRegressor(kk, weights="distance").fit(XYtr[tr], ytr[tr])
            err += ((ytr[va] - m.predict(XYtr[va])) ** 2).sum()
        if err < best:
            best, best_k = err, k
    m = KNeighborsRegressor(min(best_k, len(ytr)), weights="distance").fit(XYtr, ytr)
    return m.predict(XYte), best_k


# --------------------------------------------------------------------------- metrics
def metrics(y, yhat) -> dict:
    e = y - yhat
    return {"r2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "rmse": float(np.sqrt((e ** 2).mean())), "mae": float(np.abs(e).mean())}


def nta_bootstrap(d: pd.DataFrame, preds: dict[str, np.ndarray], pairs: list[tuple[str, str]],
                  B: int = 2000, seed: int = 0, by: str | None = None) -> pd.DataFrame:
    """Block bootstrap over NTAs (all years of a resampled NTA kept together).

    Returns point estimate and 95% percentile CI for each model's R2/RMSE/MAE and for
    paired differences (A - B) on the same resamples.
    """
    rng = np.random.default_rng(seed)
    y = d.y.to_numpy()
    blocks = (d.groupby(by).indices if by else d.groupby(unit_ids(d).to_numpy()).indices)
    keys = list(blocks)
    idx_sets = [np.concatenate([blocks[k] for k in rng.choice(keys, len(keys))]) for _ in range(B)]
    rows = []

    def stats(ix, yhat):
        return metrics(y[ix], yhat[ix])

    for name, yhat in preds.items():
        pt = metrics(y, yhat)
        bs = pd.DataFrame([stats(ix, yhat) for ix in idx_sets])
        for m in pt:
            rows.append({"what": name, "metric": m, "est": pt[m],
                         "lo": bs[m].quantile(.025), "hi": bs[m].quantile(.975)})
    for a, b in pairs:
        pa, pb = metrics(y, preds[a]), metrics(y, preds[b])
        bs = pd.DataFrame([{m: stats(ix, preds[a])[m] - stats(ix, preds[b])[m] for m in pa}
                           for ix in idx_sets])
        for m in pa:
            rows.append({"what": f"{a} - {b}", "metric": m, "est": pa[m] - pb[m],
                         "lo": bs[m].quantile(.025), "hi": bs[m].quantile(.975),
                         "p_le0" if m == "r2" else "p_ge0": float((bs[m] <= 0).mean() if m == "r2" else (bs[m] >= 0).mean())})
    return pd.DataFrame(rows)


def morans_by_year(d: pd.DataFrame, v: np.ndarray, W: np.ndarray, ntas: list[str], n_perm=499):
    """Moran's I per vintage on the contiguity graph; returns median I and median p."""
    from src.evaluation.evaluate import morans_i  # noqa: PLC0415
    idx = {n: i for i, n in enumerate(ntas)}
    out = []
    for t, g in d.groupby("vintage"):
        sel = np.array([idx[n] for n in unit_ids(g)])
        Wt = W[np.ix_(sel, sel)]
        rs = Wt.sum(1, keepdims=True)
        Wt = Wt / np.where(rs == 0, 1, rs)
        out.append(morans_i(v[g.index.to_numpy()], Wt, n_perm=n_perm, seed=0))
    a = np.array(out)
    return float(np.median(a[:, 0])), float(np.median(a[:, 1]))


def out_dir(cfg=None, sub: str = "cv_audit") -> Path:
    """results/<sub>; set UV_SMOKE=1 to write to results/_smoke/<sub> (never overwrites results)."""
    import os  # noqa: PLC0415
    root = Path(__file__).resolve().parents[2] / "results"
    p = (root / "_smoke" / sub) if os.environ.get("UV_SMOKE") else (root / sub)
    p.mkdir(parents=True, exist_ok=True)
    return p
