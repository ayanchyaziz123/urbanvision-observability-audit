"""Image quality table and reliability manifest for the fusion gate (Phase 3).

Step 1, chip quality (``naip_chip_quality.csv``, one row per year x patch):
  * ``valid_frac``: share of pixels with any non-zero band (0 = outside the mosaic);
  * ``land_frac``: share of the patch footprint on land, from the shoreline-clipped
    borough boundaries (geometric, identical every year);
  * ``quality = valid_frac * land_frac``: the share of the chip that shows imaged land;
  * ``mean_rgb``, ``mean_nir``: brightness diagnostics (not used as quality).
A spectral water index (NDWI on uint8 digital numbers) was tried and rejected: NAIP
digital numbers are not radiometrically consistent across years, and on patches that
lie entirely on land it flagged 26% (2019) and 64% (2021, autumn flights) of pixels as
water, with near-zero correlation to the true water share.

Step 2, reliability manifest (``image_manifest_<protocol>.csv``, one row per forecast
sample): for each NTA and cutoff, the latest NAIP year whose chips were all acquired
before the cutoff, with
  * ``has_naip``: 1 if such a year exists and at least one chip has quality > 0;
  * ``quality_naip``: mean chip quality over the NTA's patches in that year;
  * ``age_naip_years``: years from the median chip acquisition date to the cutoff;
  * ``naip_year`` and ``n_chips_naip``.
Nothing is imputed: an NTA without admissible imagery gets ``has_naip = 0`` and NaN
quality/age, which the model masks.

    python -m src.preprocessing.image_manifest [--protocol primary|release]
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from src.utils.config import base_parser, config_from_args, get_path
from src.utils.ledger import write_json
from src.utils.logging_utils import setup_logging

BANDS = {"R": 0, "G": 1, "B": 2, "N": 3}


def chip_stats(arr: np.ndarray) -> dict[str, float]:
    """Pixel statistics of one 4-band (R, G, B, N) uint8 chip, shape (4, H, W)."""
    a = arr.astype(np.float32)
    valid = a.max(axis=0) > 0
    n_valid = int(valid.sum())
    if n_valid == 0:
        return {"valid_frac": 0.0, "mean_rgb": np.nan, "mean_nir": np.nan}
    return {"valid_frac": n_valid / valid.size, "mean_rgb": float(a[:3][:, valid].mean()),
            "mean_nir": float(a[BANDS["N"]][valid].mean())}


def land_fraction(cfg: dict) -> pd.Series:
    """Share of each NAIP patch footprint on land (shoreline-clipped borough polygons)."""
    import geopandas as gpd  # noqa: PLC0415
    crs = cfg["study_area"]["metric_crs"]
    p = gpd.read_file(get_path(cfg, "metadata") / "patches_naip.geojson").to_crs(crs)
    land = gpd.read_file(get_path(cfg, "boundaries") / "boroughs.geojson").to_crs(crs).union_all()
    return pd.Series((p.geometry.intersection(land).area / p.geometry.area).clip(0, 1).values,
                     index=p["patch_id"], name="land_frac")


def read_ledger(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    d = pd.DataFrame(rows)
    d = d[d["status"] == "done"].drop_duplicates("key", keep="last")
    d["patch_id"] = d["key"].str.split("_", n=1).str[1]
    return d[["year", "patch_id", "nta_code", "acquisition_date", "path"]]


def chip_quality_table(cfg: dict, log) -> pd.DataFrame:
    led = read_ledger(get_path(cfg, "metadata") / "ledger_naip.jsonl")
    out = []
    for r in led.itertuples():
        p = Path(r.path)
        if not p.exists():
            log.warning("missing chip %s", p)
            continue
        with rasterio.open(p) as src:
            s = chip_stats(src.read())
        out.append({"year": int(r.year), "patch_id": r.patch_id, "nta_code": r.nta_code,
                    "acquisition_date": r.acquisition_date, **s})
    d = pd.DataFrame(out)
    d["land_frac"] = d["patch_id"].map(land_fraction(cfg))
    d["quality"] = d["valid_frac"] * d["land_frac"]
    return d


def manifest(samples: pd.DataFrame, chips: pd.DataFrame) -> pd.DataFrame:
    """Latest admissible NAIP year per (NTA, cutoff) and its reliability descriptors."""
    c = chips.copy()
    c["acq"] = pd.to_datetime(c["acquisition_date"])
    ny = c.groupby(["nta_code", "year"]).agg(
        quality_naip=("quality", "mean"), n_chips_naip=("patch_id", "size"),
        acq_max=("acq", "max"), acq_median=("acq", "median"), any_land=("quality", lambda q: bool((q > 0).any())),
    ).reset_index()
    rows = []
    for s in samples[["nta_code", "t", "cutoff"]].itertuples(index=False):
        cutoff = pd.Timestamp(s.cutoff)
        cand = ny[(ny["nta_code"] == s.nta_code) & (ny["acq_max"] < cutoff)]
        if cand.empty:
            rows.append({"nta_code": s.nta_code, "t": s.t, "has_naip": 0, "naip_year": np.nan,
                         "quality_naip": np.nan, "age_naip_years": np.nan, "n_chips_naip": 0})
            continue
        b = cand.loc[cand["year"].idxmax()]
        rows.append({"nta_code": s.nta_code, "t": s.t, "has_naip": int(b["any_land"]), "naip_year": int(b["year"]),
                     "quality_naip": float(b["quality_naip"]),
                     "age_naip_years": (cutoff - b["acq_median"]).days / 365.25,
                     "n_chips_naip": int(b["n_chips_naip"])})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> Path:
    ap = base_parser(__doc__)
    ap.add_argument("--protocol", choices=["primary", "release"], default="primary")
    ap.add_argument("--reuse-quality", action="store_true", help="skip re-reading chips if the table exists")
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    log = setup_logging("image_manifest", get_path(cfg, "logs"), args.log_level)
    proc = get_path(cfg, "processed")
    qpath = proc / "naip_chip_quality.csv"
    if args.reuse_quality and qpath.exists():
        chips = pd.read_csv(qpath)
    else:
        logging.getLogger("rasterio").setLevel(logging.ERROR)   # benign ExtraSamples TIFF notes
        chips = chip_quality_table(cfg, log)
        chips.to_csv(qpath, index=False)
    log.info("chip quality: %d chips; by year %s", len(chips), chips.groupby("year").size().to_dict())

    samples = pd.read_csv(proc / f"forecast_samples_{args.protocol}.csv")
    m = manifest(samples, chips)
    out = proc / f"image_manifest_{args.protocol}.csv"
    m.to_csv(out, index=False)

    by_year = chips.groupby("year").agg(
        n=("patch_id", "size"), valid_frac_mean=("valid_frac", "mean"),
        chips_with_gaps=("valid_frac", lambda v: int((v < 1).sum())),
        land_frac_mean=("land_frac", "mean"), chips_under_95pct_land=("land_frac", lambda w: int((w < 0.95).sum())),
        mean_rgb=("mean_rgb", "mean"), mean_nir=("mean_nir", "mean"),
        acq_first=("acquisition_date", "min"), acq_last=("acquisition_date", "max"),
        acq_missing=("acquisition_date", lambda a: int(a.isna().sum())))
    by_t = m.groupby("t").agg(has_naip=("has_naip", "mean"), naip_year=("naip_year", "median"),
                              age_median=("age_naip_years", "median"), quality_median=("quality_naip", "median"))
    write_json(get_path(cfg, "metadata") / f"image_manifest_{args.protocol}_summary.json", {
        "chips_by_year": json.loads(by_year.round(4).to_json(orient="index")),
        "manifest_by_t": json.loads(by_t.round(3).to_json(orient="index")),
    })
    log.info("chips by year:\n%s\nmanifest by cutoff year:\n%s", by_year.round(3).to_string(), by_t.round(3).to_string())
    return out


if __name__ == "__main__":
    main()
