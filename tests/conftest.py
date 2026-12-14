"""Shared fixtures. All data built here is SYNTHETIC and exists only to test software.

No result produced from these fixtures is a scientific finding.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import load_config  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    """Default config with every data path redirected to a temporary folder."""
    c = load_config()
    for key in list(c["paths"]):
        c["paths"][key] = str(tmp_path / c["paths"][key])
    c["download"]["min_free_gb"] = 0
    c["download"]["backoff_seconds"] = 0.01
    c["download"]["max_attempts"] = 3
    c["gee"]["project"] = None
    return c


@pytest.fixture
def synthetic_panel():
    """SYNTHETIC NTA-year panel with deliberately planted properties."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(30):
        base = rng.uniform(0.1, 0.4)
        for year in range(2015, 2020):
            renters = 1000 + i
            b50 = int(renters * base)
            parts = dict(rent_burden_30_34=50, rent_burden_35_39=40, rent_burden_40_49=30, rent_burden_50plus=b50)
            rows.append({
                "nta_code": f"BK{i:04d}", "borough_name": "Brooklyn", "year": year, "renter_hh_total": renters,
                **parts,
                "rent_burden_30plus_pct": sum(parts.values()) / renters,
                "rent_burden_50plus_pct": b50 / renters,       # constant over time -> persistence R2 = 1
                "eviction_count": 0.0,                          # planted all-zero column
                "zillow_rent_index": 2000.0 + year,             # planted constant-within-year column
                "median_gross_rent": 1000.0 + 10 * i + year,
            })
    df = pd.DataFrame(rows).sort_values(["nta_code", "year"])
    df["median_gross_rent_lag1"] = df.groupby("nta_code")["median_gross_rent"].shift(1)
    return df
