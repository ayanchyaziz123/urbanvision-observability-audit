"""Optional: OpenStreetMap feature counts per NTA from dated (attic) snapshots.

Using today's OSM for a 2019 input would leak future information, so each year
is queried as the map stood on ``<year>-<osm.snapshot_month_day>`` with the
Overpass ``[date:...]`` setting. Counts per NTA (buildings, shops, amenities,
transit stops, ...) are written to ``data/raw/socioeconomic/osm/osm_counts.csv``.

Caveat: changes in OSM counts mix real-world change with mapping activity.

The public Overpass server is shared, so queries are throttled; this takes
roughly (n_NTAs x n_years x delay) seconds. Enable with --set osm.enabled=true.

    python -m src.data_collection.download_osm --years 2018 2024
"""
from __future__ import annotations

import time

import pandas as pd

from src.preprocessing.image_patching import load_study_ntas
from src.utils.config import base_parser, config_from_args, get_path, year_range
from src.utils.http import get_json, session_from_config
from src.utils.ledger import Ledger
from src.utils.logging_utils import setup_logging


def poly_strings(geom, tolerance: float) -> list[str]:
    """Overpass ``poly:`` strings (lat lon pairs) for each exterior ring of a WGS84 geometry."""
    geom = geom.simplify(tolerance)
    parts = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    return [" ".join(f"{lat:.6f} {lon:.6f}" for lon, lat in p.exterior.coords) for p in parts]


def build_query(polys: list[str], selectors: dict[str, str], date_iso: str) -> str:
    stmts = []
    for i, sel in enumerate(selectors.values()):
        union = " ".join(f'{sel}(poly:"{p}");' for p in polys)
        stmts.append(f"({union})->.s{i}; .s{i} out count;")
    return f'[out:json][timeout:180][date:"{date_iso}"];\n' + "\n".join(stmts)


def parse_counts(resp: dict, names: list[str]) -> dict[str, int]:
    counts = [e for e in resp.get("elements", []) if e.get("type") == "count"]
    if len(counts) != len(names):
        raise ValueError(f"expected {len(names)} count elements, got {len(counts)}")
    return {n: int(c["tags"]["total"]) for n, c in zip(names, counts)}


def main(argv: list[str] | None = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--years", nargs=2, type=int, metavar=("START", "END"))
    parser.add_argument("--max-ntas", type=int, help="limit NTAs (smoke tests)")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    log = setup_logging("download_osm", get_path(cfg, "logs"), args.log_level)
    oc = cfg["osm"]
    if not oc.get("enabled"):
        log.info("OSM collection disabled (set --set osm.enabled=true to run)")
        return
    ntas = load_study_ntas(cfg).to_crs("EPSG:4326")
    if args.max_ntas:
        ntas = ntas.head(args.max_ntas)
    out_dir = get_path(cfg, "socioeconomic") / "osm"
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(get_path(cfg, "metadata") / "ledger_osm.jsonl")
    session = session_from_config(cfg)
    names = list(oc["counts"])

    for year in year_range(args.years or cfg["time"]["imagery_years"]):
        date_iso = f"{year}-{oc['snapshot_month_day']}T00:00:00Z"
        for nta_code, geom in zip(ntas["nta2020"], ntas.geometry):
            task = f"{year}_{nta_code}"
            if ledger.is_done(task):
                continue
            q = build_query(poly_strings(geom, oc["simplify_tolerance_deg"]), oc["counts"], date_iso)
            try:
                resp = get_json(oc["overpass_url"], data={"data": q}, session=session,
                                max_attempts=cfg["download"]["max_attempts"], backoff=10.0, timeout=(15, 240))
                ledger.mark_done(task, None, nta_code=nta_code, year=year, snapshot=date_iso, **parse_counts(resp, names))
            except Exception as exc:
                ledger.mark_failed(task, repr(exc))
                log.error("OSM %s failed: %s", task, exc)
            time.sleep(oc["polite_delay_seconds"])
        log.info("OSM %s done", year)

    rows = [r for r in ledger.records() if r["status"] == "done"]
    if rows:
        df = pd.DataFrame(rows)[["nta_code", "year", "snapshot", *names]]
        df.sort_values(["nta_code", "year"]).to_csv(out_dir / "osm_counts.csv", index=False)
        log.info("wrote %d NTA-year OSM rows", len(df))


if __name__ == "__main__":
    main()
