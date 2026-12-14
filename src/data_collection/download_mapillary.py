"""Optional: street-level images from Mapillary near NAIP patch footprints.

Street-level imagery is an *optional* modality: historical coverage in NYC is
uneven across years and neighbourhoods, and the API needs a token. The core
framework never depends on it; the modality-availability mask records where it
is missing.

Setup: create a client token at https://www.mapillary.com/dashboard/developers
and ``export MAPILLARY_ACCESS_TOKEN=MLY|...``. Images are CC BY-SA 4.0.

    python -m src.data_collection.download_mapillary --set mapillary.enabled=true --years 2019 2024
"""
from __future__ import annotations

import math
import os

import pandas as pd

from src.utils.config import base_parser, config_from_args, get_path, year_range
from src.utils.http import download_file, download_kwargs, get_json, make_session
from src.utils.ledger import Ledger
from src.utils.logging_utils import setup_logging

FIELDS = "id,captured_at,computed_geometry,compass_angle,is_pano"


def bbox_around(lon: float, lat: float, half_m: float) -> str:
    dlat = half_m / 111_320.0
    dlon = half_m / (111_320.0 * max(0.1, abs(math.cos(math.radians(lat)))))
    return f"{lon - dlon:.6f},{lat - dlat:.6f},{lon + dlon:.6f},{lat + dlat:.6f}"


def main(argv: list[str] | None = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--years", nargs=2, type=int, metavar=("START", "END"))
    parser.add_argument("--max-ntas", type=int)
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    log = setup_logging("download_mapillary", get_path(cfg, "logs"), args.log_level)
    mc = cfg["mapillary"]
    if not mc.get("enabled"):
        log.info("Mapillary disabled (optional modality); enable with --set mapillary.enabled=true")
        return
    token = os.environ.get(mc["token_env"], "").strip()
    if not token:
        log.error("%s is not set; see the module docstring. Skipping the street-level modality.", mc["token_env"])
        raise SystemExit(2)

    import geopandas as gpd

    patches = gpd.read_file(get_path(cfg, "metadata") / "patches_naip.geojson")
    patches["lon"], patches["lat"] = patches.geometry.centroid.x, patches.geometry.centroid.y
    ntas = sorted(patches["nta_code"].unique())[: args.max_ntas or None]
    api = make_session(cfg["download"]["user_agent"])
    api.headers["Authorization"] = f"OAuth {token}"  # header, so the token never appears in URLs/logs
    cdn = make_session(cfg["download"]["user_agent"])
    ledger = Ledger(get_path(cfg, "metadata") / "ledger_mapillary.jsonl")
    out_root = get_path(cfg, "streetview") / "mapillary"

    for year in year_range(args.years or cfg["time"]["imagery_years"]):
        for nta in ntas:
            task = f"{year}_{nta}"
            if ledger.is_done(task):
                continue
            found = []
            for p in patches[patches["nta_code"] == nta].itertuples():
                if len(found) >= mc["images_per_nta_year"]:
                    break
                params = {
                    "fields": f"{FIELDS},{mc['thumb_field']}", "limit": 5,
                    "bbox": bbox_around(p.lon, p.lat, mc["search_half_width_m"]),
                    "start_captured_at": f"{year}-01-01T00:00:00Z", "end_captured_at": f"{year + 1}-01-01T00:00:00Z",
                }
                try:
                    data = get_json(f"{mc['api_base']}/images", params, session=api)
                except Exception as exc:
                    log.warning("Mapillary query failed for %s: %s", p.patch_id, exc)
                    continue
                for img in data.get("data", [])[:1]:  # at most one image per patch keeps views spatially spread
                    img["patch_id"] = p.patch_id
                    found.append(img)
            for img in found:
                dest = out_root / str(year) / nta / f"{img['id']}.jpg"
                url = img.get(mc["thumb_field"])
                if url:
                    download_file(url, dest, session=cdn, **download_kwargs(cfg))
            meta = [{"id": i["id"], "patch_id": i["patch_id"], "captured_at": i.get("captured_at"),
                     "lon": i["computed_geometry"]["coordinates"][0] if i.get("computed_geometry") else None,
                     "lat": i["computed_geometry"]["coordinates"][1] if i.get("computed_geometry") else None,
                     "is_pano": i.get("is_pano"), "compass_angle": i.get("compass_angle")} for i in found]
            if meta:
                pd.DataFrame(meta).to_csv(out_root / str(year) / nta / "images.csv", index=False)
            ledger.mark_done(task, None, n_images=len(found), nta_code=nta, year=year)
        log.info("Mapillary %s done", year)


if __name__ == "__main__":
    main()
