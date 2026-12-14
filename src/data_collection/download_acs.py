"""Download ACS 5-year tract estimates for NYC from the Census Data API.

Requires a free Census API key (the API now redirects keyless requests):
    1. Request one at https://api.census.gov/data/key_signup.html
    2. export CENSUS_API_KEY=<your key>

The variables reproduce the legacy ``acs_tract_raw.csv`` columns (see
``acs.variables`` in the config) plus their margins of error. Run with
``--verify-against-legacy`` to compare the downloaded values with the legacy
file for every overlapping tract-year and confirm the variable mapping.

    python -m src.data_collection.download_acs [--years 2012 2024] [--verify-against-legacy]
"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.utils.config import (
    PROJECT_ROOT, base_parser, config_from_args, get_path, resolve_path, study_counties, year_range,
)
from src.utils.http import DownloadError, get_json, session_from_config
from src.utils.ledger import Ledger, write_json
from src.utils.logging_utils import setup_logging

# Census annotation sentinels (e.g. -666666666 = "estimate could not be computed").
SENTINELS = {-999999999, -888888888, -777777777, -666666666, -555555555, -333333333, -222222222}


class MissingCredentials(RuntimeError):
    pass


def api_key(cfg: dict) -> str:
    key = os.environ.get(cfg["acs"]["api_key_env"], "").strip()
    if not key:
        raise MissingCredentials(
            f"Environment variable {cfg['acs']['api_key_env']} is not set. The Census Data API "
            "requires a key: request one at https://api.census.gov/data/key_signup.html, then "
            f"`export {cfg['acs']['api_key_env']}=...` and rerun."
        )
    return key


def variable_ids(cfg: dict) -> dict[str, str]:
    """Map output column -> API variable, including MOE columns if configured."""
    out = {}
    for name, var in cfg["acs"]["variables"].items():
        out[name] = f"{var}E"
        if cfg["acs"].get("include_moe", True):
            out[f"{name}_moe"] = f"{var}M"
    return out


def clean_values(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    return v.mask(v.isin(SENTINELS))


def rows_to_frame(rows: list[list[str]]) -> pd.DataFrame:
    header, *body = rows
    return pd.DataFrame(body, columns=header)


def fetch_county_year(cfg: dict, year: int, county: str, key: str, session) -> pd.DataFrame:
    """All configured variables for every tract in one county and vintage."""
    ids = variable_ids(cfg)
    inv = {v: k for k, v in ids.items()}
    api_vars = list(ids.values())
    step = int(cfg["acs"]["max_vars_per_call"])
    base = f"{cfg['acs']['api_base']}/{year}/{cfg['acs']['dataset']}"
    frames = []
    for i in range(0, len(api_vars), step):
        chunk = api_vars[i:i + step]
        params = {
            "get": ",".join((["NAME"] if i == 0 else []) + chunk),
            "for": "tract:*",
            "in": f"state:{cfg['study_area']['state_fips']} county:{county}",
            "key": key,
        }
        rows = get_json(base, params, session=session, max_attempts=cfg["download"]["max_attempts"],
                        backoff=cfg["download"]["backoff_seconds"])
        frames.append(rows_to_frame(rows).set_index(["state", "county", "tract"]))
    df = pd.concat(frames, axis=1).reset_index()
    for api_var, name in inv.items():
        if api_var in df:
            df[name] = clean_values(df.pop(api_var))
    df = df.rename(columns={"NAME": "tract_name", "state": "state_fips", "county": "county_fips", "tract": "tract_code"})
    df["year"] = year
    df["geoid"] = df["state_fips"] + df["county_fips"] + df["tract_code"]
    return df


def load_release_dates(cfg: dict) -> dict[int, str | None]:
    path = resolve_path(cfg["acs"]["release_dates_file"])
    if not path.exists():
        path = PROJECT_ROOT / "configs" / "acs_release_dates.yaml"
    with open(path) as fh:
        data = yaml.safe_load(fh)
    return {int(k): v for k, v in (data.get("release_dates") or {}).items()}


def release_date(year: int, dates: dict[int, str | None]) -> tuple[str, bool]:
    """Release date of an ACS vintage and whether it came from the table (vs. fallback)."""
    d = dates.get(year)
    if d:
        return str(d), True
    return dt.date(year + 2, 1, 31).isoformat(), False


def collect(cfg: dict, years: list[int], log, overwrite: bool = False) -> Path | None:
    key = api_key(cfg)
    session = session_from_config(cfg)
    out_dir = get_path(cfg, "socioeconomic") / "acs"
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(get_path(cfg, "metadata") / "ledger_acs.jsonl")
    counties = study_counties(cfg)
    dates = load_release_dates(cfg)
    last_2010 = int(cfg["acs"]["last_2010_tract_vintage"])

    for year in years:
        for county, borough in counties.items():
            task = f"{year}_{county}"
            dest = out_dir / f"acs5_{year}_{county}.csv"
            if ledger.is_done(task) and not overwrite:
                continue
            try:
                df = fetch_county_year(cfg, year, county, key, session)
            except DownloadError as exc:
                msg = str(exc)
                if "HTTP 404" in msg or "HTTP 400" in msg:
                    ledger.mark_skipped(task, f"vintage/geography not available: {msg[:200]}")
                    log.warning("ACS %s county %s not available (not yet released?)", year, county)
                    break  # the vintage is missing for every county
                ledger.mark_failed(task, msg)
                log.error("ACS %s county %s failed: %s", year, county, msg)
                continue
            df["borough"] = borough
            df["tract_vintage"] = 2010 if year <= last_2010 else 2020
            df["release_date"], df["release_date_from_table"] = release_date(year, dates)
            df.to_csv(dest, index=False)
            ledger.mark_done(task, dest, n_tracts=len(df))
            log.info("ACS %s %s: %d tracts", year, borough, len(df))

    parts = sorted(out_dir.glob("acs5_*_*.csv"))
    if not parts:
        return None
    long = pd.concat([pd.read_csv(p, dtype={"state_fips": str, "county_fips": str, "tract_code": str, "geoid": str})
                      for p in parts], ignore_index=True)
    long = long[long["year"].isin(years)] if years else long
    combined = out_dir / "acs_tract_long.csv"
    long.sort_values(["year", "geoid"]).to_csv(combined, index=False)
    log.info("combined %d tract-year rows -> %s", len(long), combined)
    return combined


def compare_with_legacy(new: pd.DataFrame, legacy: pd.DataFrame, rtol: float = 1e-6) -> dict[str, Any]:
    """Agreement between newly downloaded and legacy tract values, per column."""
    legacy = legacy.copy()
    legacy["geoid"] = "36" + legacy["county_fips"].astype(str).str.zfill(3) + legacy["tract_code"].astype(str).str.zfill(6)
    new = new.copy()
    new["geoid"] = new["geoid"].astype(str)
    m = new.merge(legacy, on=["geoid", "year"], suffixes=("_new", "_legacy"))
    report: dict[str, Any] = {"matched_tract_years": int(len(m)), "columns": {}}
    for c in legacy.columns:
        a, b = f"{c}_new", f"{c}_legacy"
        if a not in m or b not in m or not pd.api.types.is_numeric_dtype(m[b]):
            continue
        both = m[a].notna() & m[b].notna()
        if not both.any():
            continue
        x, y = m.loc[both, a].astype(float), m.loc[both, b].astype(float)
        report["columns"][c] = {
            "n": int(both.sum()),
            "share_equal": round(float(np.isclose(x, y, rtol=rtol, atol=1e-9).mean()), 4),
            "max_abs_diff": float((x - y).abs().max()),
            "nan_mismatch": int((m[a].isna() != m[b].isna()).sum()),
        }
    return report


def main(argv: list[str] | None = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--years", nargs=2, type=int, metavar=("START", "END"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify-against-legacy", action="store_true")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    log = setup_logging("download_acs", get_path(cfg, "logs"), args.log_level)
    years = year_range(args.years or cfg["time"]["label_years"])
    try:
        combined = collect(cfg, years, log, overwrite=args.overwrite)
    except MissingCredentials as exc:
        log.error(str(exc))
        raise SystemExit(2)
    if args.verify_against_legacy and combined:
        legacy_path = get_path(cfg, "socioeconomic") / "legacy" / "acs_tract_raw.csv"
        if not legacy_path.exists():
            log.error("legacy acs_tract_raw.csv not found; run import_legacy_panel first")
            return
        report = compare_with_legacy(
            pd.read_csv(combined, dtype={"geoid": str}),
            pd.read_csv(legacy_path, dtype={"county_fips": str, "tract_code": str}),
        )
        write_json(get_path(cfg, "metadata") / "acs_legacy_comparison.json", report)
        bad = {c: v["share_equal"] for c, v in report["columns"].items() if v["share_equal"] < 0.99}
        log.info("legacy comparison: %d tract-years; columns with <99%% agreement: %s",
                 report["matched_tract_years"], bad or "none")


if __name__ == "__main__":
    main()
