"""Chip-coverage sensitivity for the tract audit (does partial image coverage limit us?).

A. Stratified evaluation of the main OOF predictions (cluster holdout, CLIP): R2 of
   image-only and coord GP, and the visual increment over coordinates, within strata of
   chips per tract (1, 2, >= 3), 95% tract-block bootstrap CIs (B).
B. Dose-response on identical tracts: tracts with >= 3 chips; tract embedding built from
   1 random chip (3 draws) vs. 2 random chips vs. all chips; image-only and
   coord GP + image residual, cluster and unit5 holdouts. If socioeconomic R2 rose
   materially with chips, coverage would be a limitation worth new imagery.
Output: results/tract_audit/coverage_strata.csv, coverage_dose.csv
    python -m src.experiments.tract_coverage [--encoder clip] [--B 500]
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from src.experiments.common import metrics, out_dir
from src.experiments.spatial_audit import Ctx, oof, residual_fusion, ridge_on
from src.experiments.tract_framework import EMB, TARGET_CLASS, coord_gp_tract, load_tract, _panel
from src.utils.config import get_path, load_config

warnings.filterwarnings("ignore")


def strata(enc, B, cfg):
    rows = []
    rng = np.random.default_rng(0)
    for t in TARGET_CLASS:
        o = pd.read_csv(out_dir(sub="tract_audit") / f"oof_{t}.csv", dtype={"unit": str})
        o = o[o.scheme == "cluster"]
        d = load_tract(t, enc, cfg=cfg).d[["unit", "vintage", "n_chips"]]
        o = o.merge(d, on=["unit", "vintage"])
        o["stratum"] = np.where(o.n_chips >= 3, ">=3", o.n_chips.astype(int).astype(str))
        for s, g in o.groupby("stratum"):
            y = g.y.to_numpy()
            cols = {"image": f"image|{enc}", "coord": "coord_gp", "coord+img": f"coord_gp+image_resid|{enc}"}
            pt = {k: metrics(y, g[v].to_numpy())["r2"] for k, v in cols.items()}
            units = g.unit.unique(); idx = g.groupby("unit").indices
            bs = []
            for _ in range(B):
                ix = np.concatenate([idx[u] for u in rng.choice(units, len(units))])
                yy = y[ix]
                r = {k: metrics(yy, g[v].to_numpy()[ix])["r2"] for k, v in cols.items()}
                bs.append([r["image"], r["coord+img"] - r["coord"]])
            bs = np.array(bs)
            rows.append({"target": t, "stratum": s, "n_rows": len(g), "n_tracts": len(units),
                         "r2_image": pt["image"], "r2_image_lo": np.quantile(bs[:, 0], .025), "r2_image_hi": np.quantile(bs[:, 0], .975),
                         "r2_coord": pt["coord"], "increment": pt["coord+img"] - pt["coord"],
                         "inc_lo": np.quantile(bs[:, 1], .025), "inc_hi": np.quantile(bs[:, 1], .975)})
    return pd.DataFrame(rows)


def dose(enc, cfg):
    proc = get_path(cfg, "processed")
    z = np.load(proc / "embeddings" / f"{EMB[enc]}.npz", allow_pickle=True)
    X = np.hstack([z["cls"], z["mean"]]) if "cls" in z.files else z["feat"]
    _, pt, _ = _panel(cfg)
    C = pd.DataFrame({"patch_id": z["patch_id"], "vintage": z["year"].astype(int), "i": np.arange(len(X))}).merge(pt, on="patch_id")
    rows = []
    for t in TARGET_CLASS:
        D = load_tract(t, enc, cfg=cfg, min_chips=3)
        key = list(zip(D.d.geoid, D.d.vintage))
        grp = C.groupby(["geoid", "vintage"]).i.apply(np.array)
        for label, k, draws in [("1 chip", 1, 3), ("2 chips", 2, 3), ("all chips", None, 1)]:
            for s in range(draws):
                rng = np.random.default_rng(100 + s)
                D.img = np.stack([X[(ix if k is None else rng.choice(ix, k, replace=False))].astype(np.float64).mean(0)
                                  for ix in (grp.loc[kk] for kk in key)])
                c = Ctx(D)
                for scheme in ["cluster", "unit5"]:
                    pi = oof(c, ridge_on(c, ["img"]), scheme)
                    gp = oof(c, coord_gp_tract(c), scheme)
                    pr = oof(c, residual_fusion(c, coord_gp_tract(c)), scheme)
                    rows.append({"target": t, "chips": label, "draw": s, "scheme": scheme, "n_rows": len(c.y),
                                 "n_tracts": int(D.d.unit.nunique()), "r2_image": metrics(c.y, pi)["r2"],
                                 "increment": metrics(c.y, pr)["r2"] - metrics(c.y, gp)["r2"]})
            print(t, label, flush=True)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--encoder", default="clip")
    ap.add_argument("--B", type=int, default=500)
    a = ap.parse_args(argv)
    cfg = load_config(None)
    out = out_dir(sub="tract_audit")
    S = strata(a.encoder, a.B, cfg); S.to_csv(out / "coverage_strata.csv", index=False)
    print(S.round(3).to_string(index=False), flush=True)
    Dd = dose(a.encoder, cfg); Dd.to_csv(out / "coverage_dose.csv", index=False)
    print(Dd.groupby(["target", "scheme", "chips"])[["r2_image", "increment"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
