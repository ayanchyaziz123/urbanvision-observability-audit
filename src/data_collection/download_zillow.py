"""Download the Zillow Observed Rent Index (ZORI) at ZIP-code level for NYC.

Zillow Research data are free for research use with attribution (see the terms at
https://www.zillow.com/research/data/). Caveats recorded in the metadata:
* ZORI starts in 2015 and covers only ZIPs with enough listings, so many lower-
  income ZIPs (e.g. in the Bronx) have no or short series.
* Zillow revises and re-smooths history. A file downloaded today is not the
  data that was available in real time, so using it as a forecasting input
  carries some look-ahead bias.

Outputs (``data/raw/socioeconomic/zillow``): monthly long table for NYC ZIPs,
annual means with month counts, and a metadata JSON.

    python -m src.data_collection.download_zillow
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

from src.utils.config import base_parser, config_from_args, get_path
from src.utils.http import download_file, download_kwargs, session_from_config, sha256_file
from src.utils.ledger import Ledger, write_json
from src.utils.logging_utils import setup_logging

ID_COLS = ["RegionID", "SizeRank", "RegionName", "RegionType", "StateName", "State", "City", "Metro", "CountyName"]


def tidy_zori(wide: pd.DataFrame, county_names: list[str]) -> pd.DataFrame:
    """Filter to NYC counties and reshape the wide monthly file to long format."""
    nyc = wide[(wide["State"] == "NY") & (wide["CountyName"].isin(county_names))]
    date_cols = [c for c in nyc.columns if c not in ID_COLS]
    long = nyc.melt(id_vars=["RegionName", "CountyName"], value_vars=date_cols, var_name="month_end", value_name="zori")
    long = long.dropna(subset=["zori"])
    long["zip_code"] = long.pop("RegionName").astype(str).str.zfill(5)
    long["month_end"] = pd.to_datetime(long["month_end"])
    long["year"] = long["month_end"].dt.year
    return long[["zip_code", "CountyName", "month_end", "year", "zori"]].sort_values(["zip_code", "month_end"])


def annualise(long: pd.DataFrame) -> pd.DataFrame:
    g = long.groupby(["zip_code", "year"])
    return g["zori"].agg(zori_mean="mean", n_months="count").reset_index()


def collect(cfg: dict, log, overwrite: bool = False) -> dict:
    zc = cfg["zillow"]
    out_dir = get_path(cfg, "socioeconomic") / "zillow"
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(get_path(cfg, "metadata") / "ledger_zillow.jsonl")
    full = out_dir / Path(zc["zori_zip_url"]).name
    meta_path = out_dir / "zori_metadata.json"
    if ledger.is_done("zori_zip") and meta_path.exists() and not overwrite:
        log.info("ZORI already collected (use --overwrite to refresh)")
        import json

        return json.loads(meta_path.read_text())
    download_file(zc["zori_zip_url"], full, session=session_from_config(cfg), overwrite=overwrite, **download_kwargs(cfg))
    digest = sha256_file(full)

    long = tidy_zori(pd.read_csv(full), zc["nyc_county_names"])
    annual = annualise(long)
    long.to_csv(out_dir / "zori_zip_monthly_nyc.csv", index=False)
    annual.to_csv(out_dir / "zori_zip_annual_nyc.csv", index=False)
    meta = {
        "source_url": zc["zori_zip_url"],
        "downloaded": dt.datetime.now().isoformat(timespec="seconds"),
        "source_sha256": digest,
        "n_zips": int(long["zip_code"].nunique()),
        "first_month": str(long["month_end"].min().date()),
        "last_month": str(long["month_end"].max().date()),
        "zips_by_county": long.drop_duplicates("zip_code")["CountyName"].value_counts().to_dict(),
        "zips_with_12_months_by_year": annual[annual["n_months"] == 12].groupby("year").size().to_dict(),
        "caveats": [
            "History is revised by Zillow; this vintage is not the real-time data.",
            "Coverage is limited to ZIPs with sufficient listings; missingness is not random.",
            "ZIP->NTA mapping (MODZCTA area overlap) is performed in preprocessing.",
        ],
    }
    write_json(out_dir / "zori_metadata.json", meta)
    ledger.mark_done("zori_zip", out_dir / "zori_zip_annual_nyc.csv", sha256=digest, n_zips=meta["n_zips"])
    if not zc.get("keep_full_file", False):
        full.unlink(missing_ok=True)
    log.info("ZORI: %d NYC ZIPs, %s to %s", meta["n_zips"], meta["first_month"], meta["last_month"])
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    collect(cfg, setup_logging("download_zillow", get_path(cfg, "logs"), args.log_level), args.overwrite)


if __name__ == "__main__":
    main()
