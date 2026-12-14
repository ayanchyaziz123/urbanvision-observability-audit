"""Import the published study's tabular data, record its schema and audit it.

The previous study's CSVs are copied (never modified) into
``data/raw/socioeconomic/legacy/``. A schema report and a data audit are
written to ``data/metadata/``. Every audit finding is computed from the data at
run time; nothing is hard-coded.

    python -m src.data_collection.import_legacy_panel
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import base_parser, config_from_args, get_path, resolve_path
from src.utils.http import sha256_file
from src.utils.ledger import Ledger, write_json
from src.utils.logging_utils import setup_logging

LEGACY_SUBDIR = "legacy"


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return float("nan") if ss_tot == 0 else 1.0 - ss_res / ss_tot


def schema_report(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "columns": [
            {
                "name": c,
                "dtype": str(df[c].dtype),
                "null_fraction": round(float(df[c].isna().mean()), 4),
                "n_unique": int(df[c].nunique(dropna=True)),
            }
            for c in df.columns
        ],
    }


def audit_panel(
    df: pd.DataFrame,
    target: str = "rent_burden_50plus_pct",
    id_col: str = "nta_code",
    year_col: str = "year",
    small_denominator: int = 200,
) -> dict[str, Any]:
    """Data-quality and leakage audit of an NTA-year panel."""
    findings: dict[str, Any] = {}
    df = df.sort_values([id_col, year_col]).reset_index(drop=True)

    findings["rows_per_year"] = {int(k): int(v) for k, v in df[year_col].value_counts().sort_index().items()}
    findings["n_units"] = int(df[id_col].nunique())
    years_per_unit = df.groupby(id_col)[year_col].nunique()
    findings["units_with_all_years"] = int((years_per_unit == df[year_col].nunique()).sum())
    findings["units_with_missing_years"] = int((years_per_unit < df[year_col].nunique()).sum())
    if "borough_name" in df:
        findings["units_per_borough"] = {k: int(v) for k, v in df.groupby("borough_name")[id_col].nunique().items()}
    findings["duplicate_unit_years"] = int(df.duplicated([id_col, year_col]).sum())

    # Columns that are identically zero, or constant within each year (no spatial signal).
    numeric = df.select_dtypes("number").drop(columns=[year_col], errors="ignore")
    findings["all_zero_columns"] = [c for c in numeric if numeric[c].fillna(0).eq(0).all()]
    within_year_constant = []
    for c in numeric:
        nun = df.groupby(year_col)[c].nunique(dropna=True)
        if (nun <= 1).all() and df[c].notna().any():
            within_year_constant.append(c)
    findings["constant_within_year_columns"] = within_year_constant

    # Definitional nesting of the 30%+ share with the 50%+ target.
    parts = ["rent_burden_30_34", "rent_burden_35_39", "rent_burden_40_49", "rent_burden_50plus", "renter_hh_total"]
    if all(p in df for p in parts) and "rent_burden_30plus_pct" in df:
        with np.errstate(divide="ignore", invalid="ignore"):
            recomputed = df[parts[:4]].sum(axis=1) / df["renter_hh_total"]
        resid = (recomputed - df["rent_burden_30plus_pct"]).abs()
        findings["rent_burden_30plus_contains_target_numerator"] = bool(np.nanmax(resid.to_numpy()) < 1e-9)
        findings["corr_30plus_vs_target_same_year"] = round(float(df[["rent_burden_30plus_pct", target]].corr().iloc[0, 1]), 4)

    # Degenerate targets.
    if target in df:
        y = df[target]
        findings["target_exactly_0"] = int((y == 0).sum())
        findings["target_exactly_1"] = int((y == 1).sum())
        findings["target_missing"] = int(y.isna().sum())
    if "renter_hh_total" in df:
        findings["rows_renter_hh_zero"] = int((df["renter_hh_total"] == 0).sum())
        findings[f"rows_renter_hh_below_{small_denominator}"] = int((df["renter_hh_total"] < small_denominator).sum())
        zero = df.loc[df["renter_hh_total"] == 0, target] if target in df else pd.Series(dtype=float)
        findings["target_value_when_no_renters"] = sorted({float(v) for v in zero.dropna().unique()})[:5]

    # Persistence baseline: y_{t+1} predicted by y_t. Duplicated unit-years are
    # dropped first: with them, shift(-1) pairs rows of the same unit that
    # belong to different duplicates (e.g. BX0802 Bronx vs Manhattan rows).
    if target in df:
        df = df.drop_duplicates([id_col, year_col], keep=False).sort_values([id_col, year_col])
        nxt = df.groupby(id_col)[target].shift(-1)
        nxt_year = df.groupby(id_col)[year_col].shift(-1)
        ok = nxt.notna() & df[target].notna() & (nxt_year == df[year_col] + 1)
        findings["persistence_r2_all_years"] = round(_r2(nxt[ok].to_numpy(), df.loc[ok, target].to_numpy()), 4)
        per_year = {}
        for yr, grp in df[ok].groupby(year_col):
            per_year[f"{int(yr)}->{int(yr) + 1}"] = {
                "r2": round(_r2(nxt[grp.index].to_numpy(), grp[target].to_numpy()), 4),
                "n": int(len(grp)),
            }
        findings["persistence_r2_by_transition"] = per_year

    # Lag columns should equal the previous year's value.
    lag_check = {}
    for c in df.columns:
        if c.endswith("_lag1") and c[:-5] in df:
            prev = df.groupby(id_col)[c[:-5]].shift(1)
            both = prev.notna() & df[c].notna()
            lag_check[c] = bool(np.allclose(prev[both], df.loc[both, c])) if both.any() else None
    findings["lag_columns_match_previous_year"] = lag_check
    return findings


def audit_tract_vintages(acs_tract: pd.DataFrame, xwalk: pd.DataFrame) -> dict[str, Any]:
    """Share of each year's tracts whose GEOID appears in the 2020 tract->NTA crosswalk."""
    a = acs_tract.copy()
    a["geoid"] = "36" + a["county_fips"].astype(str).str.zfill(3) + a["tract_code"].astype(str).str.zfill(6)
    keys = set(xwalk["geoid"].astype(str))
    out = {}
    for yr, grp in a.groupby("year"):
        out[int(yr)] = {"n_tracts": int(len(grp)), "share_geoid_in_2020_crosswalk": round(float(grp["geoid"].isin(keys).mean()), 4)}
    return out


def import_legacy(cfg: dict, log) -> dict[str, Any]:
    src_dir = resolve_path(cfg["legacy"]["source_dir"])
    dst_dir = get_path(cfg, "socioeconomic") / LEGACY_SUBDIR
    dst_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = get_path(cfg, "metadata")
    ledger = Ledger(meta_dir / "ledger_legacy.jsonl")

    if not src_dir.exists():
        raise FileNotFoundError(
            f"Legacy data folder not found: {src_dir}\nSet legacy.source_dir in configs/default.yaml "
            "or pass --set legacy.source_dir=/path/to/expanded_data"
        )

    copied = {}
    for name in cfg["legacy"]["files"]:
        src = src_dir / name
        if not src.exists():
            log.warning("legacy file missing: %s", src)
            ledger.mark_failed(name, "missing at source")
            continue
        dst = dst_dir / name
        src_hash = sha256_file(src)
        if not (dst.exists() and sha256_file(dst) == src_hash):
            shutil.copy2(src, dst)
        copied[name] = {"path": str(dst), "sha256": src_hash, "bytes": dst.stat().st_size}
        ledger.mark_done(name, dst, sha256=src_hash)
        log.info("imported %s (%d bytes)", name, dst.stat().st_size)

    report: dict[str, Any] = {"source_dir": str(src_dir), "files": copied, "schemas": {}}
    for name in copied:
        df = pd.read_csv(dst_dir / name, dtype={"tract_code": str, "county_fips": str, "geoid": str, "zip_code": str})
        report["schemas"][name] = schema_report(df)
    write_json(meta_dir / "legacy_schema.json", report)

    L = cfg["legacy"]
    panel = pd.read_csv(dst_dir / "nta_panel_final.csv")
    audit = {"panel": audit_panel(panel, L["target_column"], L["id_column"], L["year_column"])}
    if {"acs_tract_raw.csv", "tract_nta_crosswalk.csv"} <= set(copied):
        acs = pd.read_csv(dst_dir / "acs_tract_raw.csv", dtype={"tract_code": str, "county_fips": str})
        xw = pd.read_csv(dst_dir / "tract_nta_crosswalk.csv", dtype={"geoid": str})
        audit["tract_vintage_join"] = audit_tract_vintages(acs, xw)
    if "evictions_by_nta_year.csv" in copied:
        ev = pd.read_csv(dst_dir / "evictions_by_nta_year.csv")
        key = ev[L["id_column"]].astype(str)
        audit["evictions_file"] = {
            "years": sorted(int(y) for y in ev["year"].unique()),
            "key_looks_like_nta_code": bool(key.str.fullmatch(r"[A-Z]{2}\d{4}").mean() > 0.9),
            "key_examples": key.head(3).tolist(),
            "keys_matching_panel_codes": int(key.isin(set(panel[L["id_column"]])).sum()),
        }
    audit["reported_results_previous_study"] = L["reported_results"]
    write_json(meta_dir / "legacy_audit.json", audit)
    log.info("wrote legacy_schema.json and legacy_audit.json to %s", meta_dir)
    return audit


def main(argv: list[str] | None = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    log = setup_logging("import_legacy_panel", get_path(cfg, "logs"), args.log_level)
    audit = import_legacy(cfg, log)
    p = audit["panel"]
    log.info("persistence R2 (y_t -> y_t+1): %s", p.get("persistence_r2_all_years"))
    log.info("all-zero columns: %s", p["all_zero_columns"])
    log.info("constant-within-year columns: %s", p["constant_within_year_columns"])


if __name__ == "__main__":
    main()
