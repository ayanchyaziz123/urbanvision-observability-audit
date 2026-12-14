"""Google Earth Engine helpers: authentication, study geometry, tiling, export.

No credentials are assumed. ``initialize_ee`` explains what is missing and points
to docs/GEE_AUTHENTICATION.md. The tiling and geometry helpers do not need Earth
Engine, so they can be unit-tested offline.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

from src.utils.config import get_path, study_counties
from src.utils.http import download_file, download_kwargs, retry_call

# NYC DCP borough codes keyed by county FIPS.
COUNTY_TO_BOROCODE = {"061": "1", "005": "2", "047": "3", "081": "4", "085": "5"}
AUTH_DOC = "docs/GEE_AUTHENTICATION.md"


class GEEUnavailable(RuntimeError):
    """Earth Engine is not installed, not authenticated or has no cloud project."""


def require_ee():
    try:
        import ee  # noqa: WPS433
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise GEEUnavailable("earthengine-api is not installed: pip install earthengine-api") from exc
    return ee


def gee_project(cfg: dict) -> str | None:
    return cfg["gee"].get("project") or os.environ.get("EE_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT")


def initialize_ee(cfg: dict, authenticate: bool = False):
    """Initialise Earth Engine with a user or service-account credential."""
    ee = require_ee()
    project = gee_project(cfg)
    if not project:
        raise GEEUnavailable(
            "No Earth Engine cloud project configured. Set gee.project in the config, "
            f"or export EE_PROJECT=<project-id>. See {AUTH_DOC}."
        )
    sa, key = cfg["gee"].get("service_account"), cfg["gee"].get("private_key_file")
    try:
        if sa and key:
            ee.Initialize(ee.ServiceAccountCredentials(sa, os.path.expanduser(key)), project=project)
        else:
            if authenticate:
                ee.Authenticate()
            ee.Initialize(project=project)
    except Exception as exc:  # ee raises several exception types here
        raise GEEUnavailable(
            f"Earth Engine initialisation failed for project {project!r}: {exc}\n"
            f"Run `earthengine authenticate` (or pass --authenticate) and see {AUTH_DOC}."
        ) from exc
    return ee


def study_geometry_wgs84(cfg: dict):
    """Union of the study boroughs (shapely, EPSG:4326); falls back to the config bbox."""
    from shapely.geometry import box

    path = get_path(cfg, "boundaries") / "boroughs.geojson"
    if path.exists():
        import geopandas as gpd

        boros = gpd.read_file(path)
        codes = {COUNTY_TO_BOROCODE[c] for c in study_counties(cfg)}
        boros = boros[boros["borocode"].astype(str).isin(codes)].to_crs("EPSG:4326")
        if len(boros):
            return boros.union_all() if hasattr(boros, "union_all") else boros.unary_union
    return box(*cfg["study_area"]["bbox_wgs84"])


def to_ee_geometry(ee, geom, simplify_deg: float = 0.0005):
    from shapely.geometry import mapping

    return ee.Geometry(mapping(geom.simplify(simplify_deg)), proj="EPSG:4326", geodesic=False)


def make_tile_grid(geom_wgs84, metric_crs: str, tile_size_px: int, scale_m: float) -> list[dict[str, Any]]:
    """Pixel-aligned square tiles (in ``metric_crs``) that intersect ``geom_wgs84``.

    The grid origin is snapped to the tile size, so a pixel always falls in the
    same tile across years and no pixel is downloaded twice.
    """
    import geopandas as gpd
    from shapely.geometry import box

    geom = gpd.GeoSeries([geom_wgs84], crs="EPSG:4326").to_crs(metric_crs).iloc[0]
    size = tile_size_px * scale_m
    xmin, ymin, xmax, ymax = geom.bounds
    x0, y0 = math.floor(xmin / size) * size, math.floor(ymin / size) * size
    tiles = []
    ny = math.ceil((ymax - y0) / size)
    nx = math.ceil((xmax - x0) / size)
    for r in range(ny):
        for c in range(nx):
            b = (x0 + c * size, y0 + r * size, x0 + (c + 1) * size, y0 + (r + 1) * size)
            if box(*b).intersects(geom):
                tiles.append({"row": r, "col": c, "bounds": b, "width": tile_size_px, "height": tile_size_px})
    return tiles


def crs_transform(bounds: tuple[float, float, float, float], scale_m: float) -> list[float]:
    """Affine transform (GEE order) whose origin is the tile's upper-left corner."""
    xmin, _, _, ymax = bounds
    return [scale_m, 0, xmin, 0, -scale_m, ymax]


def download_ee_image(ee, image, *, bounds, scale_m: float, width: int, height: int, crs: str,
                      dest: Path, cfg: dict, session=None) -> Path:
    """Download one pixel-aligned GeoTIFF through ``getDownloadURL`` (sync, size-limited)."""
    params = {
        "crs": crs,
        "crs_transform": crs_transform(bounds, scale_m),
        "dimensions": f"{width}x{height}",
        "format": "GEO_TIFF",
    }
    url = retry_call(
        lambda: image.getDownloadURL(params),
        max_attempts=cfg["gee"]["max_attempts"],
        backoff=cfg["gee"]["backoff_seconds"],
        retry_on=(ee.EEException,),
        description=f"getDownloadURL {dest.name}",
    )
    return download_file(url, dest, session=session, **download_kwargs(cfg))
