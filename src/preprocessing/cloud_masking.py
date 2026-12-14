"""Pixel-level cloud and cloud-shadow masking for Sentinel-2 surface reflectance.

Three server-side (Earth Engine) methods are provided:

* ``cloud_score_plus`` (default): Google's Cloud Score+ ``cs_cdf`` clear-sky
  score, which flags both clouds and cloud shadows. Pixels with score below
  the threshold are masked.
* ``scl``: the Sen2Cor Scene Classification Layer shipped with L2A data
  (masks cloud shadow, medium/high-probability cloud and cirrus).
* ``s2cloudless``: s2cloudless cloud probability plus geometric shadow
  projection along the solar azimuth (Earth Engine community tutorial method).

``ee`` is passed in explicitly so that the module imports without Earth Engine.
Local NumPy helpers compute patch-level quality indicators from downloaded data.
"""
from __future__ import annotations

from typing import Any

import numpy as np

SCL_CLASSES = {
    0: "no data", 1: "saturated/defective", 2: "dark area pixels", 3: "cloud shadows",
    4: "vegetation", 5: "not vegetated", 6: "water", 7: "unclassified",
    8: "cloud medium probability", 9: "cloud high probability", 10: "thin cirrus", 11: "snow",
}


# --------------------------------------------------------------------------- SCL
def mask_scl(ee, image, classes: list[int]):
    scl = image.select("SCL")
    clear = scl.remap(list(classes), [0] * len(classes), 1)
    # SCL = 0 (no data) and 1 (saturated) are never valid.
    clear = clear.And(scl.neq(0)).And(scl.neq(1))
    return image.updateMask(clear)


# --------------------------------------------------------------- Cloud Score+
def apply_cloud_score_plus(ee, collection, cs_collection: str, band: str = "cs_cdf", threshold: float = 0.6):
    cs = ee.ImageCollection(cs_collection)
    linked = collection.linkCollection(cs, [band])
    return linked.map(lambda img: img.updateMask(img.select(band).gte(threshold)))


# ---------------------------------------------------------------- s2cloudless
def apply_s2cloudless(ee, collection, prob_collection: str, *, cloud_prob_threshold: int = 50,
                      nir_dark_threshold: float = 0.15, cloud_proj_dist_km: float = 1.0, buffer_m: int = 50):
    probs = ee.ImageCollection(prob_collection)
    joined = ee.ImageCollection(ee.Join.saveFirst("s2cloudless").apply(
        primary=collection, secondary=probs,
        condition=ee.Filter.equals(leftField="system:index", rightField="system:index"),
    ))

    def _mask(img):
        prob = ee.Image(img.get("s2cloudless")).select("probability")
        clouds = prob.gt(cloud_prob_threshold)
        not_water = img.select("SCL").neq(6)
        dark = img.select("B8").lt(nir_dark_threshold * 1e4).multiply(not_water)
        azimuth = ee.Number(90).subtract(ee.Number(img.get("MEAN_SOLAR_AZIMUTH_ANGLE")))
        projected = (clouds.directionalDistanceTransform(azimuth, int(round(cloud_proj_dist_km * 10)))
                     .reproject(crs=img.select(0).projection(), scale=100)
                     .select("distance").mask())
        shadows = projected.multiply(dark)
        cloud_or_shadow = (clouds.add(shadows).gt(0)
                           .focalMin(2).focalMax(buffer_m * 2 / 20)
                           .reproject(crs=img.select([0]).projection(), scale=20))
        return img.updateMask(cloud_or_shadow.Not())

    return joined.map(_mask)


def apply_cloud_mask(ee, collection, s2cfg: dict[str, Any]):
    method = s2cfg["cloud_mask_method"]
    if method == "cloud_score_plus":
        c = s2cfg["cloud_score_plus"]
        return apply_cloud_score_plus(ee, collection, c["collection"], c["band"], c["clear_threshold"])
    if method == "scl":
        classes = s2cfg["scl_mask_classes"]
        return collection.map(lambda img: mask_scl(ee, img, classes))
    if method == "s2cloudless":
        c = s2cfg["s2cloudless"]
        return apply_s2cloudless(ee, collection, c["collection"],
                                 cloud_prob_threshold=c["cloud_prob_threshold"],
                                 nir_dark_threshold=c["nir_dark_threshold"],
                                 cloud_proj_dist_km=c["cloud_proj_dist_km"], buffer_m=c["buffer_m"])
    raise ValueError(f"unknown cloud_mask_method: {method}")


# -------------------------------------------------------- local quality helpers
def valid_fraction(valid_obs: np.ndarray, min_obs: int = 1) -> float:
    """Share of pixels whose composite used at least ``min_obs`` clear observations."""
    return float((np.asarray(valid_obs) >= min_obs).mean())


def scl_cloud_fraction(scl: np.ndarray, classes=(3, 8, 9, 10)) -> float:
    scl = np.asarray(scl)
    valid = scl != 0
    return float(np.isin(scl[valid], classes).mean()) if valid.any() else 1.0
