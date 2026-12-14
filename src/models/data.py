"""Assemble dense tensors for UrbanVision: one graph snapshot per forecast cutoff year.

Shapes (T cutoff years, N residential NTAs, K chips per NTA, D embedding dim):
  tab      [T, N, F]   admissible tabular features (raw; imputed/scaled per split)
  chips    [T, N, K, D] embeddings of the latest admissible NAIP year, centred per NAIP year
  chip_m   [T, N, K]   chip mask (1 = chip present)
  r_img    [T, N, 3]   reliability [available, quality, age_years]
  r_tab    [T, N, 3]   [1, 1, acs_age_years]
  y, y_persist, label_m [T, N]

Per-NAIP-year centring of embeddings uses only imagery (no labels), all of which
is admissible at any cutoff where that NAIP year is used (audit B7).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from src.models.baselines import feature_columns, prepare
from src.utils.config import get_path


@dataclass
class Panel:
    years: list[int]
    ntas: list[str]
    borough: np.ndarray            # [N]
    feats: list[str]
    tab: np.ndarray                # [T, N, F] with NaN
    chips: np.ndarray              # [T, N, K, D] float32
    chip_m: np.ndarray             # [T, N, K]
    chips_delta: np.ndarray        # [T, N, K, D] current minus previous NAIP flight, same patch (0 if none)
    has_prev: np.ndarray           # [T, N] 1 if a previous NAIP flight exists for the current one
    r_img: np.ndarray              # [T, N, 3]
    r_tab: np.ndarray              # [T, N, 3]
    y: np.ndarray                  # [T, N]
    y_persist: np.ndarray          # [T, N]
    edge_index: np.ndarray         # [2, E]


def load_panel(cfg: dict, protocol: str = "primary", first_t: int = 2014, emb: str = "naip_dinov2-small") -> Panel:
    proc = get_path(cfg, "processed")
    s = prepare(pd.read_csv(proc / f"forecast_samples_{protocol}.csv"))
    s = s[s["t"] >= first_t]
    man = pd.read_csv(proc / f"image_manifest_{protocol}.csv")
    s = s.merge(man, on=["nta_code", "t"], how="left")
    feats = feature_columns(s.drop(columns=["has_naip", "naip_year", "quality_naip", "age_naip_years", "n_chips_naip"]))
    years = sorted(s["t"].unique().tolist())
    ntas = sorted(s["nta_code"].unique().tolist())
    T, N = len(years), len(ntas)
    ti = {t: i for i, t in enumerate(years)}
    ni = {n: i for i, n in enumerate(ntas)}
    it, inn = s["t"].map(ti).to_numpy(), s["nta_code"].map(ni).to_numpy()

    def dense(col, fill=np.nan):
        a = np.full((T, N), fill, dtype=np.float32)
        a[it, inn] = s[col].to_numpy(dtype=np.float32)
        return a

    tab = np.full((T, N, len(feats)), np.nan, dtype=np.float32)
    tab[it, inn] = s[feats].to_numpy(dtype=np.float32)
    y, yp = dense("y"), dense("y_persist")
    has = dense("has_naip", 0)
    r_img = np.stack([has, np.nan_to_num(dense("quality_naip"), nan=0.0), np.nan_to_num(dense("age_naip_years"), nan=0.0)], -1)
    r_tab = np.stack([np.ones((T, N), np.float32), np.ones((T, N), np.float32), dense("acs_age_years")], -1)
    borough = s.drop_duplicates("nta_code").set_index("nta_code").loc[ntas, "borough"].to_numpy()

    z = np.load(proc / "embeddings" / f"{emb}.npz")
    E = np.concatenate([z["cls"], z["mean"]], 1).astype(np.float32)
    ey = z["year"]
    for yr in np.unique(ey):                                  # centre per NAIP year
        E[ey == yr] -= E[ey == yr].mean(0)
    E /= E.std()                                              # one global scale (label-free)
    emb_df = pd.DataFrame({"year": ey, "nta": z["nta_code"], "patch": z["patch_id"], "row": np.arange(len(ey))})
    K = int(emb_df.groupby(["year", "nta"]).size().max())
    D = E.shape[1]
    lookup = {k: g.sort_values("patch")["row"].to_numpy() for k, g in emb_df.groupby(["year", "nta"])}
    chips = np.zeros((T, N, K, D), np.float32)
    chip_m = np.zeros((T, N, K), np.float32)
    chips_delta = np.zeros((T, N, K, D), np.float32)
    has_prev = np.zeros((T, N), np.float32)
    flights = sorted(int(v) for v in np.unique(ey))
    patch_of = emb_df["patch"].to_numpy()
    ny = dense("naip_year")
    for a in range(T):
        for b in range(N):
            if has[a, b] > 0 and not np.isnan(ny[a, b]):
                cur_year = int(ny[a, b])
                rows = lookup.get((cur_year, ntas[b]))
                if rows is None:
                    continue
                chips[a, b, :len(rows)] = E[rows]
                chip_m[a, b, :len(rows)] = 1
                prev_years = [f for f in flights if f < cur_year]
                prev = lookup.get((prev_years[-1], ntas[b])) if prev_years else None
                if prev is not None and list(patch_of[prev]) == list(patch_of[rows]):   # same patches, same order
                    chips_delta[a, b, :len(rows)] = E[rows] - E[prev]
                    has_prev[a, b] = 1

    e = pd.read_csv(proc / "nta_graph_edges.csv")
    e = e[e["src"].isin(ni) & e["dst"].isin(ni)]
    edge_index = np.stack([e["src"].map(ni).to_numpy(), e["dst"].map(ni).to_numpy()])
    return Panel(years, ntas, borough, feats, tab, chips, chip_m, chips_delta, has_prev, r_img, r_tab, y, yp, edge_index)


def tab_transform(tab: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    """Median-impute and standardise with statistics from training node-years only; add missing flags."""
    T, N, F = tab.shape
    flat = tab.reshape(-1, F)
    tr = flat[train_mask.reshape(-1)]
    med = np.nanmedian(tr, 0)
    med = np.where(np.isnan(med), 0, med)
    miss_cols = np.where(np.isnan(tr).any(0))[0]
    filled = np.where(np.isnan(flat), med, flat)
    mu, sd = filled[train_mask.reshape(-1)].mean(0), filled[train_mask.reshape(-1)].std(0)
    sd = np.where(sd < 1e-8, 1, sd)
    out = (filled - mu) / sd
    flags = np.isnan(flat[:, miss_cols]).astype(np.float32)
    return np.concatenate([out, flags], 1).reshape(T, N, -1).astype(np.float32)


def to_torch(p: Panel, tab_std: np.ndarray, device: str = "cpu") -> dict[str, torch.Tensor]:
    f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    return {"tab": f(tab_std), "chips": f(p.chips), "chip_m": f(p.chip_m), "r_img": f(p.r_img),
            "chips_delta": f(p.chips_delta), "has_prev": f(p.has_prev),
            "r_tab": f(np.nan_to_num(p.r_tab, nan=0.0)), "y": f(np.nan_to_num(p.y, nan=0.5)),
            "y_persist": f(np.nan_to_num(p.y_persist, nan=0.5)),
            "edge_index": torch.as_tensor(p.edge_index, dtype=torch.long, device=device)}
