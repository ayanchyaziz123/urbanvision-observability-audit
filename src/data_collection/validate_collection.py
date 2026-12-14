"""Build the dataset validation report from what is actually on disk.

Writes ``data/metadata/dataset_validation_report.{md,json}``. Every number is
read from collected files, ledgers and metadata produced by the collectors; a
source that was not collected is reported as such, never estimated.

    python -m src.data_collection.validate_collection
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_collection.gee_utils import gee_project
from src.utils.config import base_parser, config_from_args, get_path, year_range
from src.utils.ledger import Ledger, write_json
from src.utils.logging_utils import setup_logging


def _load(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def _ledger_summary(cfg: dict, name: str) -> dict[str, int]:
    p = get_path(cfg, "metadata") / f"ledger_{name}.jsonl"
    return Ledger(p).summary() if p.exists() else {}


def source_status(cfg: dict) -> list[dict[str, Any]]:
    meta = get_path(cfg, "metadata")
    socio = get_path(cfg, "socioeconomic")
    rows = []

    def add(source, status, detail):
        rows.append({"source": source, "status": status, "detail": detail})

    led = _ledger_summary(cfg, "legacy")
    add("Legacy panel (published study)", "collected" if led.get("done") else "not run", f"ledger {led}")
    led = _ledger_summary(cfg, "boundaries")
    add("NYC boundaries + tract crosswalks", "collected" if led.get("done") else "not run", f"ledger {led}")

    acs_long = socio / "acs" / "acs_tract_long.csv"
    if acs_long.exists():
        years = sorted(pd.read_csv(acs_long, usecols=["year"])["year"].unique().tolist())
        add("ACS 5-year (Census API)", "collected", f"vintages {years}; ledger {_ledger_summary(cfg, 'acs')}")
    elif not os.environ.get(cfg["acs"]["api_key_env"]):
        add("ACS 5-year (Census API)", "blocked: credentials",
            f"set {cfg['acs']['api_key_env']} (free key: https://api.census.gov/data/key_signup.html)")
    else:
        add("ACS 5-year (Census API)", "not run", "python -m src.data_collection.download_acs")

    z = _load(socio / "zillow" / "zori_metadata.json")
    add("Zillow ZORI (ZIP)", "collected" if z else "not run",
        f"{z['n_zips']} ZIPs, {z['first_month']}..{z['last_month']}" if z else "")
    e = _load(socio / "evictions" / "evictions_metadata.json")
    add("Executed evictions (NYC Open Data)", "collected" if e else "not run",
        f"{e['n_records']} records {e['date_min']}..{e['date_max']}" if e else "")

    for name, label, avail in [("sentinel2", "Sentinel-2 L2A composites (GEE)", "sentinel2_availability.json"),
                               ("naip", "NAIP aerial chips (GEE)", "naip_availability.json")]:
        led = _ledger_summary(cfg, name)
        a = _load(meta / avail)
        if led.get("done"):
            add(label, "collected", f"ledger {led}")
        elif a:
            add(label, "probed only", "availability probed; imagery not yet exported")
        elif not gee_project(cfg):
            add(label, "blocked: credentials", "Earth Engine project/auth required (docs/GEE_AUTHENTICATION.md)")
        else:
            add(label, "not run", "")

    led = _ledger_summary(cfg, "osm")
    add("OpenStreetMap attic counts (optional)",
        "partial" if led.get("done") else ("disabled" if not cfg["osm"]["enabled"] else "not run"), f"ledger {led}")
    led = _ledger_summary(cfg, "mapillary")
    add("Mapillary street-level (optional)",
        "collected" if led.get("done") else ("disabled" if not cfg["mapillary"]["enabled"] else "not run"),
        f"ledger {led}")
    return rows


def temporal_overlap(cfg: dict) -> dict[str, Any]:
    """Eligible one-year-ahead (t -> t+1) observations given label and imagery years."""
    meta = get_path(cfg, "metadata")
    acs_long = get_path(cfg, "socioeconomic") / "acs" / "acs_tract_long.csv"
    legacy = get_path(cfg, "socioeconomic") / "legacy" / "nta_panel_final.csv"
    if acs_long.exists():
        label_years, label_src = sorted(pd.read_csv(acs_long, usecols=["year"])["year"].unique().tolist()), "downloaded ACS"
    elif legacy.exists():
        label_years, label_src = sorted(pd.read_csv(legacy, usecols=["year"])["year"].unique().tolist()), "legacy panel"
    else:
        return {}
    s2 = _load(meta / "sentinel2_availability.json")
    if s2:
        img_years = sorted({int(k.split("_")[0]) for k, v in s2["composites"].items() if v["usable"]})
        img_src = "Sentinel-2 availability probe"
    else:
        img_years, img_src = year_range(cfg["time"]["imagery_years"]), "config (proposed, NOT yet verified)"
    pairs = [t for t in img_years if t in label_years and t + 1 in label_years]
    return {"label_years": label_years, "label_source": label_src, "imagery_years": img_years,
            "imagery_source": img_src, "eligible_input_years_t": pairs,
            "n_transitions": len(pairs)}


def residential_audit(cfg: dict) -> dict[str, Any] | None:
    """Re-run the legacy audit on residential NTAs only (2020 NTA type 0)."""
    from src.data_collection.import_legacy_panel import audit_panel

    panel_p = get_path(cfg, "socioeconomic") / "legacy" / "nta_panel_final.csv"
    nta_p = get_path(cfg, "boundaries") / "nta2020.geojson"
    if not (panel_p.exists() and nta_p.exists()):
        return None
    import geopandas as gpd

    types = gpd.read_file(nta_p, columns=["nta2020", "ntatype"])
    keep = set(types.loc[types["ntatype"].astype(str).isin([str(t) for t in cfg["patches"]["keep_nta_types"]]), "nta2020"])
    panel = pd.read_csv(panel_p)
    sub = panel[panel[cfg["legacy"]["id_column"]].isin(keep)]
    L = cfg["legacy"]
    out = audit_panel(sub, L["target_column"], L["id_column"], L["year_column"])
    return {k: out[k] for k in ("n_units", "rows_per_year", "duplicate_unit_years", "target_exactly_0",
                                "target_exactly_1", "rows_renter_hh_zero", "persistence_r2_all_years",
                                "persistence_r2_by_transition") if k in out}


def build_report(cfg: dict) -> dict[str, Any]:
    meta = get_path(cfg, "metadata")
    report = {
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "sources": source_status(cfg),
        "legacy_audit": _load(meta / "legacy_audit.json"),
        "legacy_audit_residential": residential_audit(cfg),
        "boundaries": _load(meta / "boundary_inspection.json"),
        "patches": {s: _load(meta / f"patches_{s}_summary.json") for s in ("naip", "sentinel2")},
        "temporal_overlap": temporal_overlap(cfg),
        "acs_legacy_comparison": _load(meta / "acs_legacy_comparison.json"),
    }
    return report


def render_markdown(r: dict[str, Any]) -> str:
    L: list[str] = []
    w = L.append
    w("# UrbanVision dataset validation report\n")
    w(f"Generated {r['generated']} by `python -m src.data_collection.validate_collection`. "
      "All values are computed from files on disk.\n")
    w("## 1. Source status\n")
    w("| Source | Status | Detail |\n|---|---|---|")
    for s in r["sources"]:
        w(f"| {s['source']} | {s['status']} | {s['detail']} |")

    la = (r.get("legacy_audit") or {}).get("panel")
    if la:
        w("\n## 2. Legacy panel audit (`nta_panel_final.csv`)\n")
        w(f"- Rows per year: {la['rows_per_year']}")
        w(f"- NTAs: {la['n_units']} ({la['units_with_missing_years']} without all years); by borough {la.get('units_per_borough')}")
        w(f"- Duplicate NTA-years: {la['duplicate_unit_years']}")
        w(f"- **All-zero columns:** {la['all_zero_columns']}")
        w(f"- **Columns constant within every year (no spatial variation):** {la['constant_within_year_columns']}")
        if "rent_burden_30plus_contains_target_numerator" in la:
            w(f"- **`rent_burden_30plus_pct` contains the target's numerator:** "
              f"{la['rent_burden_30plus_contains_target_numerator']} (same-year r = {la['corr_30plus_vs_target_same_year']})")
        w(f"- Target exactly 0: {la.get('target_exactly_0')}, exactly 1: {la.get('target_exactly_1')}; "
          f"rows with zero renter households: {la.get('rows_renter_hh_zero')} (target recorded as {la.get('target_value_when_no_renters')})")
        small = [k for k in la if k.startswith("rows_renter_hh_below_")]
        if small:
            w(f"- Rows with fewer than {small[0].rsplit('_', 1)[-1]} renter households: {la[small[0]]}")
        w(f"- **Persistence baseline R² (y_t → y_t+1), all years:** {la.get('persistence_r2_all_years')}")
        w("\n| Transition | Persistence R² | n |\n|---|---|---|")
        for k, v in (la.get("persistence_r2_by_transition") or {}).items():
            w(f"| {k} | {v['r2']} | {v['n']} |")
        tv = r["legacy_audit"].get("tract_vintage_join")
        if tv:
            w("\n**Legacy tract→NTA join coverage by ACS vintage (naive GEOID match to 2020 crosswalk):**\n")
            w("| Vintage | Tracts | Share matched |\n|---|---|---|")
            for y, v in tv.items():
                w(f"| {y} | {v['n_tracts']} | {v['share_geoid_in_2020_crosswalk']} |")
        ev = r["legacy_audit"].get("evictions_file")
        if ev:
            w(f"\nLegacy eviction file: keyed by NTA codes? {ev['key_looks_like_nta_code']} "
              f"(examples {ev['key_examples']}); keys matching panel codes: {ev['keys_matching_panel_codes']}.")
        rr = r["legacy_audit"].get("reported_results_previous_study")
        if rr:
            w(f"\nPreviously reported LightGBM R² values (kept verbatim, not re-computed): {rr}")

    ra = r.get("legacy_audit_residential")
    if ra:
        w("\n### 2b. Same audit restricted to residential NTAs (2020 NTA type 0)\n")
        w(f"- NTAs: {ra['n_units']}; duplicate NTA-years: {ra['duplicate_unit_years']}; target exactly 0: "
          f"{ra['target_exactly_0']}, exactly 1: {ra['target_exactly_1']}; zero-renter rows: {ra['rows_renter_hh_zero']}")
        w(f"- **Persistence R², all years:** {ra['persistence_r2_all_years']}")
        w("\n| Transition | Persistence R² | n |\n|---|---|---|")
        for k, v in (ra.get("persistence_r2_by_transition") or {}).items():
            w(f"| {k} | {v['r2']} | {v['n']} |")

    b = r.get("boundaries") or {}
    if b:
        w("\n## 3. Boundaries and crosswalk\n")
        n = b.get("nta2020", {})
        w(f"- 2020 NTAs: {n.get('n_features')} by borough {n.get('by_borough')}; by type {n.get('by_type')}")
        w(f"- NTA land area (km²): {n.get('area_km2')}; invalid geometries: {n.get('invalid_geometries')}")
        m = b.get("legacy_panel_match")
        if m:
            w(f"- Legacy panel: {m['conclusion']}. Panel NTAs by NTA type: {m['panel_codes_by_nta_type']}")
        c = b.get("tract_crosswalk")
        if c:
            w(f"- 2010-vintage tracts matched by naive GEOID join: {c.get('share_matched_by_naive_geoid_join')}; "
              f"via Census relationship file: {c.get('share_matched_via_relationship_file')}; "
              f"2010 tracts split across ≥2 NTAs: {c.get('n_2010_tracts_split_across_multiple_ntas')}")

    p = r.get("patches") or {}
    if any(p.values()):
        w("\n## 4. Patch footprints\n")
        w("| Source | Footprint (m) | NTAs | Patches | Per-NTA min/median/max | NTAs below target | Overlapping pairs |\n|---|---|---|---|---|---|---|")
        for s, v in p.items():
            if v:
                pp = v["patches_per_nta"]
                w(f"| {s} | {v['footprint_m']} | {v['n_ntas']} | {v['n_patches']} | {pp['min']}/{pp['median']}/{pp['max']} | "
                  f"{v['ntas_below_target']} | {v['overlapping_pairs']} |")

    t = r.get("temporal_overlap") or {}
    if t:
        w("\n## 5. Temporal overlap of labels and imagery\n")
        w(f"- Label years ({t['label_source']}): {t['label_years']}")
        w(f"- Imagery years ({t['imagery_source']}): {t['imagery_years']}")
        w(f"- Input years t with both imagery at t and a label at t+1: {t['eligible_input_years_t']} "
          f"→ **{t['n_transitions']} transitions**")

    c = r.get("acs_legacy_comparison")
    if c:
        w("\n## 6. Downloaded ACS vs legacy tract file\n")
        w(f"Matched tract-years: {c['matched_tract_years']}\n")
        w("| Column | n | Share equal | Max abs diff |\n|---|---|---|---|")
        for k, v in c["columns"].items():
            w(f"| {k} | {v['n']} | {v['share_equal']} | {v['max_abs_diff']:.4g} |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    log = setup_logging("validate_collection", get_path(cfg, "logs"), args.log_level)
    report = build_report(cfg)
    meta = get_path(cfg, "metadata")
    write_json(meta / "dataset_validation_report.json", report)
    (meta / "dataset_validation_report.md").write_text(render_markdown(report))
    for s in report["sources"]:
        log.info("%-40s %s", s["source"], s["status"])
    log.info("wrote %s", meta / "dataset_validation_report.md")


if __name__ == "__main__":
    main()
