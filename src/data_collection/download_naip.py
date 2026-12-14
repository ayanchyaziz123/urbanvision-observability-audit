"""NAIP aerial imagery (USDA/NAIP/DOQQ) for NYC via Earth Engine.

NAIP is not annual: New York is flown roughly every two to three years, and the
resolution changed over time (1 m earlier, 0.6 m or finer later). This module:

  1. probes which NAIP years, dates, bands and resolutions actually exist over
     the study area (``data/metadata/naip_availability.json``);
  2. exports fixed geographic footprints (``patches_naip.geojson``, from
     ``src.preprocessing.image_patching``) for every available year, resampled
     to a constant ground sampling distance (footprint_m / chip_px) so years
     are comparable. Each chip is tagged with its DOQQ acquisition date.

Requires Earth Engine credentials (docs/GEE_AUTHENTICATION.md).

    python -m src.data_collection.download_naip --probe-only
    python -m src.data_collection.download_naip --max-chips 50
"""
from __future__ import annotations

import datetime as dt
from typing import Any

from src.data_collection.gee_utils import (
    GEEUnavailable, download_ee_image, initialize_ee, study_geometry_wgs84, to_ee_geometry,
)
from src.preprocessing.image_patching import build_patch_table
from src.utils.config import base_parser, config_from_args, get_path, year_range
from src.utils.http import check_disk_space, retry_call, session_from_config
from src.utils.ledger import Ledger, write_json
from src.utils.logging_utils import setup_logging


def probe(ee, cfg: dict, region, log) -> dict[str, Any]:
    col = ee.ImageCollection(cfg["naip"]["collection"]).filterBounds(region)

    def _feat(img):
        return ee.Feature(img.geometry(), {
            "date": img.date().format("YYYY-MM-dd"),
            "scale": img.select(0).projection().nominalScale(),
            "bands": img.bandNames(),
        })

    feats = retry_call(lambda: col.map(_feat).getInfo(), max_attempts=cfg["gee"]["max_attempts"],
                       backoff=cfg["gee"]["backoff_seconds"], retry_on=(ee.EEException,), description="NAIP probe")
    years: dict[int, dict[str, Any]] = {}
    for f in feats["features"]:
        p = f["properties"]
        y = int(p["date"][:4])
        e = years.setdefault(y, {"n_doqq": 0, "dates": set(), "scales_m": set(), "bands": set()})
        e["n_doqq"] += 1
        e["dates"].add(p["date"])
        e["scales_m"].add(round(float(p["scale"]), 2))
        e["bands"].update(p["bands"])
    report = {
        "collection": cfg["naip"]["collection"], "probed": dt.datetime.now().isoformat(timespec="seconds"),
        "years": {y: {"n_doqq": v["n_doqq"], "first_date": min(v["dates"]), "last_date": max(v["dates"]),
                      "n_distinct_dates": len(v["dates"]), "scales_m": sorted(v["scales_m"]),
                      "bands": sorted(v["bands"])} for y, v in sorted(years.items())},
    }
    write_json(get_path(cfg, "metadata") / "naip_availability.json", report)
    # DOQQ footprints with dates, used to tag each chip with its acquisition date.
    footprints = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": f["geometry"], "properties": {"date": f["properties"]["date"]}}
        for f in feats["features"]]}
    write_json(get_path(cfg, "metadata") / "naip_doqq_footprints.geojson", footprints)
    log.info("NAIP years over study area: %s", {y: v["n_doqq"] for y, v in report["years"].items()})
    return report


def chip_dates(cfg: dict, patches, year: int) -> dict[str, str]:
    """Acquisition date of the DOQQ that covers each patch centre in ``year``."""
    import geopandas as gpd
    import pandas as pd

    path = get_path(cfg, "metadata") / "naip_doqq_footprints.geojson"
    doqq = gpd.read_file(path)
    # GeoPandas parses ISO dates into datetimes; normalise to "YYYY-MM-DD" text.
    doqq["date"] = pd.to_datetime(doqq["date"]).dt.strftime("%Y-%m-%d")
    doqq = doqq[doqq["date"].str.startswith(str(year))]
    metric = patches.to_crs(cfg["study_area"]["metric_crs"])
    centres = gpd.GeoDataFrame(patches[["patch_id"]], geometry=metric.geometry.centroid,
                               crs=metric.crs).to_crs(doqq.crs)
    j = gpd.sjoin(centres, doqq[["date", "geometry"]], how="left", predicate="within")
    # Overlapping DOQQs: keep the latest date (matches the mosaic's top image only approximately).
    return j.sort_values("date").groupby("patch_id")["date"].last().dropna().to_dict()


def main(argv: list[str] | None = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--years", nargs="+", type=int, help="NAIP years to export (default: all available)")
    parser.add_argument("--max-chips", type=int, help="limit chips per year (smoke tests)")
    parser.add_argument("--authenticate", action="store_true")
    parser.add_argument("--patches", default="patches_naip.geojson",
                        help="footprint file in data/metadata (e.g. patches_naip_topup.geojson); "
                             "a non-default file uses its own ledger")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    log = setup_logging("download_naip", get_path(cfg, "logs"), args.log_level)
    try:
        ee = initialize_ee(cfg, authenticate=args.authenticate)
    except GEEUnavailable as exc:
        log.error(str(exc))
        raise SystemExit(2)

    import geopandas as gpd

    region = to_ee_geometry(ee, study_geometry_wgs84(cfg))
    report = probe(ee, cfg, region, log)
    if args.probe_only:
        return

    window = set(year_range(cfg["time"]["imagery_years"]))
    years = args.years or cfg["naip"]["years"] or [y for y in map(int, report["years"]) if y in window]
    patch_path = get_path(cfg, "metadata") / args.patches
    if not patch_path.exists() and args.patches == "patches_naip.geojson":
        build_patch_table(cfg, "naip", log)
    patches = gpd.read_file(patch_path).to_crs(cfg["study_area"]["metric_crs"])
    nc = cfg["naip"]
    scale = nc["footprint_m"] / nc["chip_px"]
    lname = "ledger_naip.jsonl" if args.patches == "patches_naip.geojson" else f"ledger_{patch_path.stem}.jsonl"
    ledger = Ledger(get_path(cfg, "metadata") / lname)
    session = session_from_config(cfg)
    col = ee.ImageCollection(nc["collection"]).filterBounds(region)

    for year in years:
        available = report["years"].get(year) or report["years"].get(str(year))
        if not available:
            log.warning("no NAIP coverage in %s; skipping", year)
            continue
        use_bands = [b for b in nc["bands"] if b in available["bands"]]
        mosaic = col.filterDate(f"{year}-01-01", f"{year + 1}-01-01").mosaic().select(use_bands).toUint8()
        dates = chip_dates(cfg, patches, year)
        out_dir = get_path(cfg, "aerial") / "naip" / str(year)
        done = 0
        for row in patches.itertuples():
            if args.max_chips and done >= args.max_chips:
                break
            task = f"{year}_{row.patch_id}"
            dest = out_dir / f"{row.patch_id}.tif"
            if ledger.is_done(task):
                done += 1
                continue
            b = row.geometry.bounds
            try:
                check_disk_space(out_dir, cfg["download"]["min_free_gb"])
                download_ee_image(ee, mosaic, bounds=b, scale_m=scale, width=nc["chip_px"], height=nc["chip_px"],
                                  crs=cfg["study_area"]["metric_crs"], dest=dest, cfg=cfg, session=session)
                ledger.mark_done(task, dest, nta_code=row.nta_code, year=year,
                                 acquisition_date=dates.get(row.patch_id), bands=use_bands)
                done += 1
            except Exception as exc:
                ledger.mark_failed(task, repr(exc))
                log.error("chip %s failed: %s", task, exc)
                if exc.__class__.__name__ == "InsufficientDiskSpace":
                    raise
        log.info("NAIP %s: %d chips", year, done)


if __name__ == "__main__":
    main()
