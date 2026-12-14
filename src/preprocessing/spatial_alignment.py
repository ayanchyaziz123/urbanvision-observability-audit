"""Geographic crosswalks between census-tract vintages and 2020 NTAs.

ACS 5-year vintages up to 2019 are tabulated on 2010 census tracts; later
vintages use 2020 tracts. The 2020 NTAs are built from 2020 tracts, so 2010
tract estimates must be apportioned through the Census Bureau's 2020<->2010
tract relationship file before they can be aggregated to 2020 NTAs. A naive
GEOID join silently drops every tract whose GEOID changed in 2020.

Weights use land-area overlap (``AREALAND_PART``), a standard but imperfect
proxy: it assumes housing units are spread uniformly over a tract's land.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_tract_relationship(path: str | Path, state_fips: str = "36") -> pd.DataFrame:
    """Parse the pipe-delimited Census ``tab20_tract20_tract10_stXX.txt`` file."""
    rel = pd.read_csv(path, sep="|", dtype=str, encoding="utf-8-sig")
    for c in ("AREALAND_TRACT_20", "AREALAND_TRACT_10", "AREALAND_PART", "AREAWATER_PART"):
        rel[c] = pd.to_numeric(rel[c], errors="coerce").fillna(0)
    rel = rel.dropna(subset=["GEOID_TRACT_20", "GEOID_TRACT_10"])
    return rel[rel["GEOID_TRACT_10"].str.startswith(state_fips)]


def tract10_to_tract20_weights(rel: pd.DataFrame, counties: list[str] | None = None) -> pd.DataFrame:
    """Share of each 2010 tract's land area that falls in each 2020 tract.

    Returns columns ``geoid10, geoid20, weight``; weights sum to 1 per 2010 tract
    (2010 tracts with no land area are dropped).
    """
    r = rel.copy()
    if counties:
        r = r[r["GEOID_TRACT_10"].str[2:5].isin(counties)]
    r = r[(r["AREALAND_TRACT_10"] > 0) & (r["AREALAND_PART"] > 0)]
    r["weight"] = r["AREALAND_PART"] / r["AREALAND_TRACT_10"]
    out = r[["GEOID_TRACT_10", "GEOID_TRACT_20", "weight"]].rename(
        columns={"GEOID_TRACT_10": "geoid10", "GEOID_TRACT_20": "geoid20"}
    )
    # Normalise to guard against rounding in the published areas.
    out["weight"] = out["weight"] / out.groupby("geoid10")["weight"].transform("sum")
    return out.reset_index(drop=True)


def tract20_to_nta_table(equiv: pd.DataFrame, geoid_col: str = "geoid", nta_col: str = "ntacode") -> pd.DataFrame:
    """Normalise the NYC 2020 tract->NTA equivalency to ``geoid20, nta_code``."""
    t = equiv[[geoid_col, nta_col]].astype(str).rename(columns={geoid_col: "geoid20", nta_col: "nta_code"})
    if t["geoid20"].duplicated().any():
        raise ValueError("2020 tract->NTA equivalency is not one-to-one")
    return t


def tract10_to_nta20_weights(rel: pd.DataFrame, equiv2020: pd.DataFrame, counties: list[str] | None = None) -> pd.DataFrame:
    """2010 tract -> 2020 NTA weights (``geoid10, nta_code, weight``)."""
    w = tract10_to_tract20_weights(rel, counties).merge(tract20_to_nta_table(equiv2020), on="geoid20", how="left")
    w = w.dropna(subset=["nta_code"])
    return w.groupby(["geoid10", "nta_code"], as_index=False)["weight"].sum()


def apportion_counts(
    tract_df: pd.DataFrame,
    weights: pd.DataFrame,
    count_cols: list[str],
    tract_key: str,
    weight_tract_key: str,
    target_key: str = "nta_code",
) -> pd.DataFrame:
    """Apportion additive tract counts to target units with crosswalk weights.

    Only additive quantities (counts) may be apportioned this way. Medians and
    Gini coefficients are not additive; they need a separate approximation
    (see ``tabular_processing``) and must be documented as such.
    """
    m = tract_df.merge(weights, left_on=tract_key, right_on=weight_tract_key, how="inner")
    for c in count_cols:
        m[c] = m[c] * m["weight"]
    return m.groupby(target_key, as_index=False)[count_cols].sum(min_count=1)
