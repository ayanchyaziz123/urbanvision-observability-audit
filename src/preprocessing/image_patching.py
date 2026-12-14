"""Geographically meaningful patch footprints for each NTA.

Footprints are cells of one citywide grid aligned to a fixed origin. Each cell
belongs to at most one NTA (the one covering most of it), and the same
footprints are reused for every year. As a result:

* no ground area is sampled twice within a year (no duplicate-image leakage
  between NTAs that end up in different spatial folds);
* changes between years reflect the ground, not a different sample.

If an NTA has more eligible cells than ``n_per_nta``, a spatially spread subset
is chosen by farthest-point sampling (deterministic). Small NTAs keep all their
cells, so the number of patches per NTA varies; the model handles that with
attention pooling. Patches are never duplicated to pad a count.

    python -m src.preprocessing.image_patching --source naip
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import base_parser, config_from_args, get_path, study_counties
from src.utils.ledger import write_json
from src.utils.logging_utils import setup_logging


def _farthest_point_order(xy: np.ndarray, k: int, start: int) -> np.ndarray:
    chosen = [start]
    d = np.linalg.norm(xy - xy[start], axis=1)
    while len(chosen) < k:
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(xy - xy[nxt], axis=1))
    return np.array(chosen)


def sample_patch_footprints(
    ntas,
    id_col: str = "nta2020",
    footprint_m: float = 224.0,
    n_per_nta: int = 20,
    strategy: str = "grid",
    min_inside_fraction: float = 0.5,
    seed: int = 42,
):
    """Return a GeoDataFrame of square footprints (in the NTAs' metric CRS).

    ``ntas`` must use a projected CRS in metres.
    """
    import geopandas as gpd
    import shapely

    if ntas.crs is None or not ntas.crs.is_projected:
        raise ValueError("ntas must use a projected (metric) CRS")
    f = float(footprint_m)
    xmin, ymin, xmax, ymax = ntas.total_bounds
    x0, y0 = math.floor(xmin / f) * f, math.floor(ymin / f) * f
    rng = np.random.default_rng(seed)

    best: dict[tuple[int, int], tuple[float, str]] = {}
    for nta_id, poly in zip(ntas[id_col].astype(str), ntas.geometry):
        bx0, by0, bx1, by1 = poly.bounds
        cols = np.arange(math.floor((bx0 - x0) / f), math.ceil((bx1 - x0) / f))
        rows = np.arange(math.floor((by0 - y0) / f), math.ceil((by1 - y0) / f))
        if not len(cols) or not len(rows):
            continue
        cc, rr = np.meshgrid(cols, rows)
        cc, rr = cc.ravel(), rr.ravel()
        cells = shapely.box(x0 + cc * f, y0 + rr * f, x0 + (cc + 1) * f, y0 + (rr + 1) * f)
        frac = shapely.area(shapely.intersection(cells, poly)) / (f * f)
        for r, c, fr in zip(rr, cc, frac):
            if fr > best.get((r, c), (0.0, ""))[0]:
                best[(int(r), int(c))] = (float(fr), nta_id)

    records = []
    by_nta: dict[str, list[tuple[int, int, float]]] = {}
    for (r, c), (fr, nta_id) in best.items():
        if fr >= min_inside_fraction:
            by_nta.setdefault(nta_id, []).append((r, c, fr))

    for nta_id, poly in zip(ntas[id_col].astype(str), ntas.geometry):
        cells = by_nta.get(nta_id, [])
        fallback = False
        if not cells:
            # NTA too small or thin for any cell to be mostly inside: centre one
            # footprint on a point guaranteed to lie inside the polygon.
            p = poly.representative_point()
            cells = [(None, None, float(shapely.area(shapely.intersection(
                shapely.box(p.x - f / 2, p.y - f / 2, p.x + f / 2, p.y + f / 2), poly)) / (f * f)))]
            fallback = True
        if len(cells) > n_per_nta:
            xy = np.array([[x0 + (c + .5) * f, y0 + (r + .5) * f] for r, c, _ in cells])
            if strategy == "grid":
                cen = np.array(poly.centroid.coords[0])
                order = _farthest_point_order(xy, n_per_nta, int(np.argmin(np.linalg.norm(xy - cen, axis=1))))
            elif strategy == "random":
                order = rng.choice(len(cells), size=n_per_nta, replace=False)
            else:
                raise ValueError(f"unknown strategy {strategy}")
            cells = [cells[i] for i in sorted(order)]
        for i, (r, c, fr) in enumerate(cells):
            if fallback:
                p = poly.representative_point()
                cx, cy = p.x, p.y
            else:
                cx, cy = x0 + (c + .5) * f, y0 + (r + .5) * f
            records.append({
                "patch_id": f"{nta_id}_{i:02d}", "nta_code": nta_id, "grid_row": r, "grid_col": c,
                "inside_fraction": round(fr, 4), "fallback_centre": fallback,
                "x_center": cx, "y_center": cy, "footprint_m": f,
                "geometry": shapely.box(cx - f / 2, cy - f / 2, cx + f / 2, cy + f / 2),
            })
    return gpd.GeoDataFrame(records, geometry="geometry", crs=ntas.crs)


def load_study_ntas(cfg: dict):
    """2020 NTAs in the study counties, filtered to the configured NTA types, metric CRS."""
    import geopandas as gpd

    path = get_path(cfg, "boundaries") / "nta2020.geojson"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run python -m src.data_collection.download_boundaries")
    nta = gpd.read_file(path)
    nta = nta[nta["countyfips"].astype(str).isin(study_counties(cfg))]
    keep = [str(t) for t in cfg["patches"]["keep_nta_types"]]
    nta = nta[nta["ntatype"].astype(str).isin(keep)]
    return nta.to_crs(cfg["study_area"]["metric_crs"]).reset_index(drop=True)


def footprint_for(cfg: dict, source: str) -> float:
    if source == "naip":
        return float(cfg["naip"]["footprint_m"])
    if source == "sentinel2":
        return float(cfg["patches"]["sentinel2_footprint_m"])
    raise ValueError(source)


def build_patch_table(cfg: dict, source: str, log=None) -> Path:
    pc = cfg["patches"]
    ntas = load_study_ntas(cfg)
    patches = sample_patch_footprints(
        ntas, "nta2020", footprint_for(cfg, source), pc["n_per_nta"], pc["strategy"],
        pc["min_inside_fraction"], cfg["project"]["seed"],
    )
    out = get_path(cfg, "metadata") / f"patches_{source}.geojson"
    patches.to_crs("EPSG:4326").to_file(out, driver="GeoJSON")
    counts = patches.groupby("nta_code").size()
    summary = {
        "source": source, "footprint_m": footprint_for(cfg, source), "n_ntas": int(len(ntas)),
        "n_patches": int(len(patches)), "patches_per_nta": {
            "min": int(counts.min()), "median": float(counts.median()), "max": int(counts.max())},
        "ntas_below_target": int((counts < pc["n_per_nta"]).sum()),
        "fallback_centre_patches": int(patches["fallback_centre"].sum()),
        "overlapping_pairs": int(_count_overlaps(patches)),
    }
    write_json(get_path(cfg, "metadata") / f"patches_{source}_summary.json", summary)
    if log:
        log.info("patches (%s): %s", source, summary)
    return out


def _count_overlaps(patches) -> int:
    """Pairs of footprints whose interiors overlap (should be 0 apart from fallbacks)."""
    import geopandas as gpd

    j = gpd.sjoin(patches[["patch_id", "geometry"]], patches[["patch_id", "geometry"]], predicate="overlaps")
    return int((j["patch_id_left"] < j["patch_id_right"]).sum())


def main(argv: list[str] | None = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--source", choices=["naip", "sentinel2"], default="naip")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    build_patch_table(cfg, args.source, setup_logging("image_patching", get_path(cfg, "logs"), args.log_level))


if __name__ == "__main__":
    main()
