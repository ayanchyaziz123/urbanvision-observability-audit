"""Sentinel-2 L2A (COPERNICUS/S2_SR_HARMONIZED) seasonal composites for NYC via Earth Engine.

Pipeline per (year, season):
  1. Availability probe: count scenes over the study area (not assumed).
  2. Scene pre-filter on CLOUDY_PIXEL_PERCENTAGE, then pixel-level cloud and
     shadow masking (Cloud Score+ by default; SCL or s2cloudless optional).
  3. Median composite of the configured bands, scaled reflectance (x1e4, uint16),
     plus a ``valid_obs`` band: the number of clear observations behind each
     pixel, used later as an image-quality indicator.
  4. Export as pixel-aligned GeoTIFF tiles (EPSG:32618, 10 m), resumable through
     a ledger, or as one Google Drive export task per composite.

Requires Earth Engine credentials and a cloud project (docs/GEE_AUTHENTICATION.md).

    python -m src.data_collection.download_satellite --probe-only
    python -m src.data_collection.download_satellite --years 2019 2024
    python -m src.data_collection.download_satellite --dry-run      # no Earth Engine needed
"""
from __future__ import annotations

import datetime as dt
from typing import Any

from src.data_collection.gee_utils import (
    GEEUnavailable, download_ee_image, initialize_ee, make_tile_grid, study_geometry_wgs84, to_ee_geometry,
)
from src.preprocessing.cloud_masking import apply_cloud_mask
from src.utils.config import base_parser, config_from_args, get_path, year_range
from src.utils.http import check_disk_space, retry_call, session_from_config
from src.utils.ledger import Ledger, write_json
from src.utils.logging_utils import setup_logging


def bands(cfg: dict) -> list[str]:
    s2 = cfg["sentinel2"]
    return list(s2["rgb_bands"]) + (list(s2["multispectral_bands"]) if s2["include_multispectral"] else [])


def season_window(cfg: dict, year: int, season: str) -> tuple[str, str]:
    start, end = cfg["sentinel2"]["seasons"][season]
    end_date = dt.date.fromisoformat(f"{year}-{end}") + dt.timedelta(days=1)  # filterDate end is exclusive
    return f"{year}-{start}", end_date.isoformat()


def raw_collection(ee, cfg: dict, region, start: str, end: str):
    return ee.ImageCollection(cfg["sentinel2"]["collection"]).filterBounds(region).filterDate(start, end)


def build_composite(ee, cfg: dict, region, start: str, end: str):
    s2 = cfg["sentinel2"]
    col = raw_collection(ee, cfg, region, start, end).filter(
        ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", s2["scene_cloud_prefilter_pct"]))
    masked = apply_cloud_mask(ee, col, s2).select(bands(cfg))
    reducer = {"median": ee.Reducer.median(), "mean": ee.Reducer.mean()}[s2["composite_reducer"]]
    comp = masked.reduce(reducer).rename(bands(cfg))
    valid = masked.select(bands(cfg)[0]).count().rename("valid_obs")
    image = comp.addBands(valid).toUint16()
    return image, col


def probe(ee, cfg: dict, region, years: list[int], seasons: list[str], log) -> dict[str, Any]:
    """Scene counts and acquisition dates per (year, season); nothing is assumed."""
    s2 = cfg["sentinel2"]
    report: dict[str, Any] = {"collection": s2["collection"], "probed": dt.datetime.now().isoformat(timespec="seconds"),
                              "composites": {}}
    for year in years:
        for season in seasons:
            start, end = season_window(cfg, year, season)
            col = raw_collection(ee, cfg, region, start, end)
            kept = col.filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", s2["scene_cloud_prefilter_pct"]))
            info = retry_call(lambda: ee.Dictionary({
                "n_scenes": col.size(),
                "n_after_prefilter": kept.size(),
                "dates": kept.aggregate_array("system:time_start"),
                "cloud_pct": kept.aggregate_array("CLOUDY_PIXEL_PERCENTAGE"),
                "tiles": kept.aggregate_array("MGRS_TILE").distinct(),
            }).getInfo(), max_attempts=cfg["gee"]["max_attempts"], backoff=cfg["gee"]["backoff_seconds"],
                retry_on=(ee.EEException,), description=f"probe {year} {season}")
            dates = sorted({dt.datetime.fromtimestamp(t / 1000, dt.timezone.utc).date().isoformat() for t in info["dates"]})
            key = f"{year}_{season}"
            report["composites"][key] = {
                "window": [start, end], "n_scenes": info["n_scenes"], "n_after_prefilter": info["n_after_prefilter"],
                "acquisition_dates": dates, "mgrs_tiles": info["tiles"],
                "median_scene_cloud_pct": (sorted(info["cloud_pct"])[len(info["cloud_pct"]) // 2]
                                           if info["cloud_pct"] else None),
                "usable": info["n_after_prefilter"] >= s2["min_images_per_composite"],
            }
            log.info("S2 %s: %d scenes, %d after pre-filter, usable=%s", key, info["n_scenes"],
                     info["n_after_prefilter"], report["composites"][key]["usable"])
    write_json(get_path(cfg, "metadata") / "sentinel2_availability.json", report)
    return report


def plan(cfg: dict) -> dict[str, Any]:
    """Tile plan and storage estimate; does not need Earth Engine."""
    s2 = cfg["sentinel2"]
    tiles = make_tile_grid(study_geometry_wgs84(cfg), cfg["study_area"]["metric_crs"], s2["tile_size_px"], s2["scale_m"])
    n_bands = len(bands(cfg)) + 1
    per_comp = len(tiles) * s2["tile_size_px"] ** 2 * n_bands * 2
    n_comp = len(year_range(cfg["time"]["imagery_years"])) * len(s2["default_seasons"])
    return {"n_tiles_per_composite": len(tiles), "bands": bands(cfg) + ["valid_obs"],
            "est_bytes_per_composite_uncompressed": per_comp,
            "est_total_gb_uncompressed": round(per_comp * n_comp / 1024**3, 2), "tiles": tiles}


def export_tiles(ee, cfg: dict, image, key: str, tiles: list[dict], log, max_tiles: int | None = None) -> dict:
    s2 = cfg["sentinel2"]
    out_dir = get_path(cfg, "satellite") / "sentinel2" / key
    ledger = Ledger(get_path(cfg, "metadata") / "ledger_sentinel2.jsonl")
    session = session_from_config(cfg)
    done = failed = 0
    for t in tiles[: max_tiles or None]:
        task = f"{key}_r{t['row']:03d}_c{t['col']:03d}"
        dest = out_dir / f"{task}.tif"
        if ledger.is_done(task):
            done += 1
            continue
        try:
            check_disk_space(out_dir, cfg["download"]["min_free_gb"])
            download_ee_image(ee, image, bounds=t["bounds"], scale_m=s2["scale_m"], width=t["width"],
                              height=t["height"], crs=cfg["study_area"]["metric_crs"], dest=dest, cfg=cfg,
                              session=session)
            ledger.mark_done(task, dest, bounds=t["bounds"])
            done += 1
        except Exception as exc:
            ledger.mark_failed(task, repr(exc))
            failed += 1
            log.error("tile %s failed: %s", task, exc)
            if exc.__class__.__name__ == "InsufficientDiskSpace":
                raise
    log.info("%s: %d tiles done, %d failed", key, done, failed)
    return {"done": done, "failed": failed}


def main(argv: list[str] | None = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--years", nargs=2, type=int, metavar=("START", "END"))
    parser.add_argument("--seasons", nargs="+")
    parser.add_argument("--probe-only", action="store_true", help="only write sentinel2_availability.json")
    parser.add_argument("--dry-run", action="store_true", help="print the tile plan without Earth Engine")
    parser.add_argument("--export-to-drive", action="store_true", help="start Drive export tasks instead")
    parser.add_argument("--drive-folder", default="UrbanVision_S2")
    parser.add_argument("--max-tiles", type=int, help="limit tiles per composite (smoke tests)")
    parser.add_argument("--authenticate", action="store_true", help="run the interactive ee.Authenticate() flow")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    log = setup_logging("download_satellite", get_path(cfg, "logs"), args.log_level)
    years = year_range(args.years or cfg["time"]["imagery_years"])
    seasons = args.seasons or cfg["sentinel2"]["default_seasons"]

    p = plan(cfg)
    if args.dry_run:
        log.info("plan: %d tiles/composite, bands %s, ~%.2f GB uncompressed for %d year(s) x %d season(s)",
                 p["n_tiles_per_composite"], p["bands"], p["est_total_gb_uncompressed"], len(years), len(seasons))
        return
    try:
        ee = initialize_ee(cfg, authenticate=args.authenticate)
    except GEEUnavailable as exc:
        log.error(str(exc))
        raise SystemExit(2)

    region = to_ee_geometry(ee, study_geometry_wgs84(cfg))
    availability = probe(ee, cfg, region, years, seasons, log)
    if args.probe_only:
        return

    for key, info in availability["composites"].items():
        if not info["usable"]:
            log.warning("skipping %s: only %d scenes after pre-filter", key, info["n_after_prefilter"])
            continue
        year, season = key.split("_", 1)
        start, end = season_window(cfg, int(year), season)
        image, _ = build_composite(ee, cfg, region, start, end)
        meta = {**info, "bands": p["bands"], "scale_m": cfg["sentinel2"]["scale_m"],
                "crs": cfg["study_area"]["metric_crs"], "cloud_mask_method": cfg["sentinel2"]["cloud_mask_method"],
                "reducer": cfg["sentinel2"]["composite_reducer"], "reflectance_scale": 1e-4}
        write_json(get_path(cfg, "satellite") / "sentinel2" / key / "composite_metadata.json", meta)
        if args.export_to_drive:
            task = ee.batch.Export.image.toDrive(
                image=image, description=f"S2_{key}", folder=args.drive_folder, region=region,
                scale=cfg["sentinel2"]["scale_m"], crs=cfg["study_area"]["metric_crs"], maxPixels=1e10)
            task.start()
            log.info("started Drive export %s (task id %s)", key, task.id)
        else:
            export_tiles(ee, cfg, image, key, p["tiles"], log, args.max_tiles)


if __name__ == "__main__":
    main()
