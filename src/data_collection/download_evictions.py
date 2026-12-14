"""Download executed residential evictions (NYC Open Data, City Marshals).

The legacy panel's eviction columns are zero for every row because its
eviction file is keyed by NTA *name* while the panel is keyed by NTA *code*.
This module re-collects the source records with coordinates so they can be
joined spatially to 2020 NTAs during preprocessing.

Only non-identifying fields are requested (no addresses, docket numbers or
marshal names). The series starts in 2017 and has a structural break during
the 2020-2022 eviction moratoria.

    python -m src.data_collection.download_evictions
"""
from __future__ import annotations

import pandas as pd

from src.utils.config import base_parser, config_from_args, get_path
from src.utils.http import get_json, session_from_config
from src.utils.ledger import Ledger, write_json
from src.utils.logging_utils import setup_logging


def collect(cfg: dict, log, overwrite: bool = False) -> pd.DataFrame:
    ec = cfg["evictions"]
    out_dir = get_path(cfg, "socioeconomic") / "evictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "evictions_executed.csv"
    ledger = Ledger(get_path(cfg, "metadata") / "ledger_evictions.jsonl")
    if ledger.is_done("evictions") and not overwrite:
        log.info("evictions already collected: %s", dest)
        return pd.read_csv(dest)

    url = f"https://{cfg['boundaries']['socrata_domain']}/resource/{ec['dataset_id']}.json"
    session = session_from_config(cfg)
    pages, offset = [], 0
    while True:
        params = {"$select": ",".join(ec["fields"]), "$order": ":id", "$limit": ec["page_size"], "$offset": offset}
        if ec.get("residential_only", True):
            params["$where"] = "residential_commercial_ind='Residential'"
        rows = get_json(url, params, session=session, max_attempts=cfg["download"]["max_attempts"])
        if not rows:
            break
        pages.append(pd.DataFrame(rows))
        offset += len(rows)
        log.info("evictions: %d records", offset)
        if len(rows) < ec["page_size"]:
            break
    df = pd.concat(pages, ignore_index=True)
    df["executed_date"] = pd.to_datetime(df["executed_date"], errors="coerce")
    for c in ("latitude", "longitude"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df.to_csv(dest, index=False)
    meta = {
        "dataset_id": ec["dataset_id"],
        "n_records": int(len(df)),
        "date_min": str(df["executed_date"].min().date()),
        "date_max": str(df["executed_date"].max().date()),
        "share_with_coordinates": round(float(df[["latitude", "longitude"]].notna().all(axis=1).mean()), 4),
        "records_by_year": df["executed_date"].dt.year.value_counts().sort_index().astype(int).to_dict(),
    }
    write_json(out_dir / "evictions_metadata.json", meta)
    ledger.mark_done("evictions", dest, **{k: v for k, v in meta.items() if k != "records_by_year"})
    log.info("evictions: %d records %s..%s", meta["n_records"], meta["date_min"], meta["date_max"])
    return df


def main(argv: list[str] | None = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    collect(cfg, setup_logging("download_evictions", get_path(cfg, "logs"), args.log_level), args.overwrite)


if __name__ == "__main__":
    main()
