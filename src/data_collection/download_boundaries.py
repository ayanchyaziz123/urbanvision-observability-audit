"""Download NYC geographic boundaries and crosswalks, then inspect identifiers.

Sources (no credentials required):
* NYC Open Data (Socrata): 2020 NTAs, 2020 census tracts, tract->NTA
  equivalencies (2020 and 2010), borough boundaries, MODZCTA.
* U.S. Census Bureau: 2020<->2010 census tract relationship file (New York).

After downloading, the NTA identifiers are compared with the legacy panel and
the 2010->2020 crosswalk coverage is measured. Results:
``data/metadata/boundary_inspection.json``.

    python -m src.data_collection.download_boundaries
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.preprocessing.spatial_alignment import (
    load_tract_relationship,
    tract10_to_nta20_weights,
    tract20_to_nta_table,
)
from src.utils.config import base_parser, config_from_args, get_path, study_counties
from src.utils.http import download_file, download_kwargs, session_from_config, sha256_file
from src.utils.ledger import Ledger, write_json
from src.utils.logging_utils import setup_logging

# 2020 NTA type codes, labelled from the NTA names in the downloaded file
# (e.g. 8 = LaGuardia/JFK, 9 = Prospect Park, 5 = Rikers Island).
NTA_TYPES = {
    "0": "residential",
    "5": "correctional (Rikers Island)",
    "6": "special-use (military, Navy Yard, UN, rail yards)",
    "7": "cemetery",
    "8": "airport",
    "9": "park/open space",
}


def boundary_path(cfg: dict, key: str) -> Path:
    spec = cfg["boundaries"]["datasets"][key]
    return get_path(cfg, "boundaries") / f"{key}.{spec['format']}"


def relationship_path(cfg: dict) -> Path:
    return get_path(cfg, "boundaries") / cfg["boundaries"]["census_tract_relationship"]["filename"]


def download_all(cfg: dict, log, overwrite: bool = False) -> dict[str, str]:
    session = session_from_config(cfg)
    kw = download_kwargs(cfg)
    ledger = Ledger(get_path(cfg, "metadata") / "ledger_boundaries.jsonl")
    domain = cfg["boundaries"]["socrata_domain"]
    out: dict[str, str] = {}

    for key, spec in cfg["boundaries"]["datasets"].items():
        dest = boundary_path(cfg, key)
        if ledger.is_done(key) and not overwrite:
            out[key] = str(dest)
            continue
        url = f"https://{domain}/resource/{spec['id']}.{spec['format']}"
        try:
            download_file(url, dest, params={"$limit": 100000}, session=session, overwrite=overwrite, **kw)
            ledger.mark_done(key, dest, url=url, dataset_id=spec["id"], sha256=sha256_file(dest))
            log.info("downloaded %s -> %s", spec["description"], dest.name)
            out[key] = str(dest)
        except Exception as exc:  # keep going; the validator reports failures
            ledger.mark_failed(key, repr(exc), url=url)
            log.error("failed %s: %s", key, exc)

    rel = cfg["boundaries"]["census_tract_relationship"]
    dest = relationship_path(cfg)
    if not ledger.is_done("tract_relationship") or overwrite:
        try:
            download_file(rel["url"], dest, session=session, overwrite=overwrite, **kw)
            ledger.mark_done("tract_relationship", dest, url=rel["url"], sha256=sha256_file(dest))
            log.info("downloaded census tract relationship file -> %s", dest.name)
        except Exception as exc:
            ledger.mark_failed("tract_relationship", repr(exc), url=rel["url"])
            log.error("failed tract relationship file: %s", exc)
    out["tract_relationship"] = str(dest)
    return out


def inspect_boundaries(cfg: dict, log) -> dict[str, Any]:
    """Compare boundary identifiers with the legacy panel and measure crosswalk coverage."""
    import geopandas as gpd

    report: dict[str, Any] = {}
    counties = list(study_counties(cfg))
    metric_crs = cfg["study_area"]["metric_crs"]

    nta_path = boundary_path(cfg, "nta2020")
    if nta_path.exists():
        nta = gpd.read_file(nta_path)
        nta["ntatype"] = nta["ntatype"].astype(str)
        areas_km2 = nta.to_crs(metric_crs).area / 1e6
        report["nta2020"] = {
            "n_features": int(len(nta)),
            "columns": [c for c in nta.columns if c != "geometry"],
            "crs": str(nta.crs),
            "invalid_geometries": int((~nta.is_valid).sum()),
            "by_borough": {k: int(v) for k, v in nta["boroname"].value_counts().items()},
            "by_type": {f"{k} ({NTA_TYPES.get(k, 'unknown')})": int(v) for k, v in nta["ntatype"].value_counts().items()},
            "area_km2": {q: round(float(areas_km2.quantile(p)), 3) for q, p in
                         [("min", 0), ("p10", .1), ("median", .5), ("p90", .9), ("max", 1)]},
        }
        legacy = get_path(cfg, "socioeconomic") / "legacy" / "nta_panel_final.csv"
        if legacy.exists():
            panel = pd.read_csv(legacy, usecols=["nta_code", "borough_name"]).drop_duplicates("nta_code")
            codes = set(nta["nta2020"].astype(str))
            pcodes = set(panel["nta_code"].astype(str))
            types = nta.set_index("nta2020")["ntatype"].to_dict()
            in_study = nta[nta["countyfips"].astype(str).isin(counties)]
            not_in_panel = sorted(set(in_study["nta2020"]) - pcodes)
            report["legacy_panel_match"] = {
                "panel_codes": len(pcodes),
                "panel_codes_found_in_2020_ntas": len(pcodes & codes),
                "panel_codes_not_in_2020_ntas": sorted(pcodes - codes),
                "panel_codes_by_nta_type": pd.Series([types.get(c, "missing") for c in pcodes]).value_counts().to_dict(),
                "study_area_2020_ntas_absent_from_panel": not_in_panel,
                "absent_by_type": pd.Series([types[c] for c in not_in_panel]).value_counts().to_dict() if not_in_panel else {},
                "conclusion": (
                    "Panel identifiers are 2020 NTA codes" if pcodes <= codes else
                    "Some panel identifiers are not 2020 NTA codes: a crosswalk is required"
                ),
            }

    rel_path = relationship_path(cfg)
    eq_path = boundary_path(cfg, "tract2020_nta2020")
    if rel_path.exists() and eq_path.exists():
        rel = load_tract_relationship(rel_path, cfg["study_area"]["state_fips"])
        equiv = pd.read_csv(eq_path, dtype=str)
        t20 = tract20_to_nta_table(equiv)
        w = tract10_to_nta20_weights(rel, equiv, counties)
        rel_study = rel[rel["GEOID_TRACT_10"].str[2:5].isin(counties)]
        tracts10 = set(rel_study["GEOID_TRACT_10"])
        cov: dict[str, Any] = {
            "n_2010_tracts_in_study_area": len(tracts10),
            "n_2010_tracts_mapped_via_relationship_file": int(w["geoid10"].nunique()),
            "n_2010_tracts_split_across_multiple_ntas": int((w.groupby("geoid10").size() > 1).sum()),
            "n_2020_tracts_in_equivalency": int(len(t20)),
        }
        legacy_acs = get_path(cfg, "socioeconomic") / "legacy" / "acs_tract_raw.csv"
        if legacy_acs.exists():
            acs = pd.read_csv(legacy_acs, usecols=["county_fips", "tract_code", "year"], dtype=str)
            acs["geoid"] = "36" + acs["county_fips"].str.zfill(3) + acs["tract_code"].str.zfill(6)
            old = acs[acs["year"].astype(int) <= cfg["acs"]["last_2010_tract_vintage"]]
            old_ids = set(old["geoid"])
            cov["legacy_2010_vintage_tracts"] = len(old_ids)
            cov["share_matched_by_naive_geoid_join"] = round(len(old_ids & set(t20["geoid20"])) / max(len(old_ids), 1), 4)
            cov["share_matched_via_relationship_file"] = round(len(old_ids & set(w["geoid10"])) / max(len(old_ids), 1), 4)
        report["tract_crosswalk"] = cov
        out = get_path(cfg, "processed") / "crosswalk_tract2010_nta2020.csv"
        w.to_csv(out, index=False)
        report["tract_crosswalk"]["output"] = str(out)
    write_json(get_path(cfg, "metadata") / "boundary_inspection.json", report)
    log.info("wrote boundary_inspection.json")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    log = setup_logging("download_boundaries", get_path(cfg, "logs"), args.log_level)
    if not args.inspect_only:
        download_all(cfg, log, overwrite=args.overwrite)
    report = inspect_boundaries(cfg, log)
    if "legacy_panel_match" in report:
        log.info("legacy match: %s", report["legacy_panel_match"]["conclusion"])
    if "tract_crosswalk" in report:
        log.info("crosswalk coverage: %s", {k: v for k, v in report["tract_crosswalk"].items() if k.startswith("share")})


if __name__ == "__main__":
    main()
