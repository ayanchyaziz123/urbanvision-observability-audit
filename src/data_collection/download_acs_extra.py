"""Supplementary ACS 5-year tract tables for the tract-level audit (poverty, education).

Kept separate from download_acs.py so the original raw files and ledger are untouched.
Variable meanings were checked against the Census API variable metadata for the 2012
and 2024 vintages (labels identical apart from punctuation):
  B17001_001  Total (population for whom poverty status is determined)
  B17001_002  Income in the past 12 months below poverty level
  B15003_001  Total (population 25 years and over)
  B15003_022  Bachelor's degree
  B15003_023  Master's degree
  B15003_024  Professional school degree
  B15003_025  Doctorate degree

Output: data/raw/socioeconomic/acs_extra/acs5x_<year>_<county>.csv and acs_extra_long.csv
Requires CENSUS_API_KEY (see download_acs.py).

    python -m src.data_collection.download_acs_extra [--years 2012 2024]
"""
from __future__ import annotations

import copy

import pandas as pd

from src.data_collection.download_acs import api_key, fetch_county_year
from src.utils.config import base_parser, config_from_args, get_path, study_counties, year_range
from src.utils.http import DownloadError, session_from_config
from src.utils.ledger import Ledger
from src.utils.logging_utils import setup_logging

EXTRA = {
    "poverty_universe": "B17001_001",
    "below_poverty": "B17001_002",
    "edu_universe_25plus": "B15003_001",
    "edu_bachelors": "B15003_022",
    "edu_masters": "B15003_023",
    "edu_professional": "B15003_024",
    "edu_doctorate": "B15003_025",
}


def main(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--years", nargs=2, type=int, metavar=("START", "END"), default=[2012, 2024])
    a = p.parse_args(argv)
    cfg = config_from_args(a)
    log = setup_logging("download_acs_extra", get_path(cfg, "logs"))
    c2 = copy.deepcopy(cfg); c2["acs"]["variables"] = EXTRA
    key, session = api_key(cfg), session_from_config(cfg)
    out = get_path(cfg, "socioeconomic") / "acs_extra"; out.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(get_path(cfg, "metadata") / "ledger_acs_extra.jsonl")
    last_2010 = int(cfg["acs"]["last_2010_tract_vintage"])
    for year in range(a.years[0], a.years[1] + 1):
        for county, borough in study_counties(cfg).items():
            task = f"{year}_{county}"
            if ledger.is_done(task):
                continue
            try:
                df = fetch_county_year(c2, year, county, key, session)
            except DownloadError as exc:
                ledger.mark_failed(task, str(exc)[:300]); log.error("%s failed: %s", task, exc); continue
            df["borough"] = borough
            df["tract_vintage"] = 2010 if year <= last_2010 else 2020
            dest = out / f"acs5x_{year}_{county}.csv"
            df.to_csv(dest, index=False); ledger.mark_done(task, dest, n_tracts=len(df))
            log.info("ACS extra %s %s: %d tracts", year, borough, len(df))
    parts = sorted(out.glob("acs5x_*_*.csv"))
    long = pd.concat([pd.read_csv(x, dtype={"state_fips": str, "county_fips": str, "tract_code": str, "geoid": str})
                      for x in parts], ignore_index=True)
    long.sort_values(["year", "geoid"]).to_csv(out / "acs_extra_long.csv", index=False)
    log.info("combined %d rows", len(long))


if __name__ == "__main__":
    main()
