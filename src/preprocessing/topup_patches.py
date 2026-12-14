"""Coverage top-up chips for the tract audit (Direction C).

The original chips were placed per NTA (<= 20 per NTA), so tracts are partly covered
(1-chip tracts: ~34% of area). This adds 224 m chips, on a 56 m lattice, inside each tract
(chip centroid within the tract, >= 50% of the chip inside it), greedily choosing the
candidate that adds the most uncovered tract area, until the tract has MAX_CHIPS chips or no
candidate adds >= MIN_NEW of a chip area. Overlap with existing chips is allowed but counted
only once. Writes data/metadata/patches_naip_topup.geojson (same columns as
patches_naip.geojson; patch_id 'TU<geoid>_<k>').

    python -m src.preprocessing.topup_patches [--max-chips 4] [--dry-run]
"""
from __future__ import annotations

import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from src.utils.config import get_path, load_config

F, STEP = 224.0, 56.0


def plan(cfg, max_chips=4, min_new=0.30):
    crs = cfg["study_area"]["metric_crs"]
    meta = get_path(cfg, "metadata")
    P = gpd.read_file(meta / "patches_naip.geojson").to_crs(crs)
    T = gpd.read_file(get_path(cfg, "boundaries") / "tracts2020.geojson").to_crs(crs)
    T["geoid"] = T.geoid.astype(str)
    pt = pd.read_csv(get_path(cfg, "processed") / "patch_tract.csv", dtype=str)
    have = pt.groupby("geoid").size()
    T = T[T.geoid.isin(have.index)].copy()
    sidx = P.sindex
    rows = []
    for r in T.itertuples():
        g = r.geometry
        near = P.iloc[list(sidx.query(g, predicate="intersects"))]
        covered = near.geometry.union_all().intersection(g) if len(near) else g.buffer(0).difference(g)
        n = int(have[r.geoid])
        minx, miny, maxx, maxy = g.bounds
        cands = [box(x - F / 2, y - F / 2, x + F / 2, y + F / 2)
                 for x in np.arange(minx, maxx + STEP, STEP) for y in np.arange(miny, maxy + STEP, STEP)]
        cands = [b for b in cands if g.contains(b.centroid) and b.intersection(g).area >= 0.5 * F * F]
        k = 0
        while n < max_chips and cands:
            gain = np.array([b.intersection(g).difference(covered).area for b in cands])
            j = int(gain.argmax())
            if gain[j] < min_new * F * F:
                break
            b = cands.pop(j)
            covered = covered.union(b.intersection(g))
            rows.append({"patch_id": f"TU{r.geoid}_{k}", "nta_code": r.nta2020, "geoid": r.geoid,
                         "inside_fraction": b.intersection(g).area / (F * F), "fallback_centre": False,
                         "x_center": b.centroid.x, "y_center": b.centroid.y, "footprint_m": F, "geometry": b})
            n += 1; k += 1
    return gpd.GeoDataFrame(rows, crs=crs), T


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-chips", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(None)
    G, T = plan(cfg, a.max_chips)
    print(f"top-up chips: {len(G)} over {G.geoid.nunique() if len(G) else 0} of {len(T)} tracts")
    if not a.dry_run and len(G):
        out = get_path(cfg, "metadata") / "patches_naip_topup.geojson"
        G.to_file(out, driver="GeoJSON"); print("wrote", out)


if __name__ == "__main__":
    main()
