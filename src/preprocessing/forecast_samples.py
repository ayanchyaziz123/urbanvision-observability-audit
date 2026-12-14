"""Release-aware forecasting samples (Phase 3).

For each forecast cutoff tau_t = 31 Dec of year t and each residential NTA i, the
sample is (inputs admissible at tau_t) -> y_{i,t+1}, the ACS 5-year vintage t+1.

* ACS: the latest admissible vintage v(t) is the latest vintage whose public
  release date is strictly before tau_t (``configs/acs_release_dates.yaml``; a
  null date uses the conservative fallback vintage+2, 31 January). Features are
  taken from v and v-1 (and their difference). ``acs_age_years`` = t+1 - v.
* Evictions: counts executed in calendar years t and t-1, per 1,000 renter
  households of vintage v. Missing (not zero) before the records start.
* ZORI: the Dec(t-1)..Nov(t) window from ``nta_zori_year.csv`` plus its
  coverage; missing where no ZIP covers the NTA (masked later, never imputed).
* ``y_persist`` = y_{i,v}: the persistence forecast under the same information set.

Sensitivity protocol (``--protocol release``): the cutoff moves to the release
date of vintage t, so v(t) = t when the release is known.

    python -m src.preprocessing.forecast_samples [--protocol primary|release]
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.utils.config import base_parser, config_from_args, get_path, resolve_path
from src.utils.ledger import write_json
from src.utils.logging_utils import setup_logging

TARGET = "rent_burden_50plus_pct"
ACS_FEATURES = [
    TARGET, "rent_burden_50plus_pct_computed", "rent_burden_30plus_pct", "vacancy_rate", "renter_share",
    "unemployment_rate", "transit_commute_rate", "renter_severe_crowding_rate", "renter_income_ratio",
    "rent_to_income", "median_hh_income_wavg", "renter_median_income_wavg", "median_gross_rent_wavg",
    "gini_coefficient_wavg", "renter_hh_total", "population",
]


def release_dates(cfg: dict) -> dict[int, date]:
    """Vintage -> public release date, with the conservative fallback for unknown dates."""
    with open(resolve_path(cfg["acs"]["release_dates_file"])) as fh:
        spec = yaml.safe_load(fh)
    out = {}
    for v, d in spec["release_dates"].items():
        out[int(v)] = date.fromisoformat(str(d)) if d else date(int(v) + 2, 1, 31)
    return out


def latest_admissible(cutoff: date, rel: dict[int, date], available: set[int], inclusive: bool = False) -> int | None:
    """Latest available vintage released before ``cutoff`` (on or before it if ``inclusive``)."""
    ok = [v for v in available if v in rel and (rel[v] <= cutoff if inclusive else rel[v] < cutoff)]
    return max(ok) if ok else None


def build_samples(panel: pd.DataFrame, ev: pd.DataFrame, zo: pd.DataFrame, rel: dict[int, date],
                  protocol: str = "primary") -> pd.DataFrame:
    vint = set(int(v) for v in panel["vintage"].unique())
    p = panel.set_index(["nta_code", "vintage"])
    evi = ev.set_index(["nta_code", "year"])["evictions_executed"]
    ev_years = set(ev["year"].unique())
    zoi = zo.set_index(["nta_code", "year"])
    rows = []
    for t in sorted(vint):
        if t + 1 not in vint:
            continue
        cutoff = date(t, 12, 31) if protocol == "primary" else rel.get(t, date(t + 2, 1, 31))
        v = latest_admissible(cutoff, rel, vint, inclusive=protocol == "release")
        if v is None or v - 1 not in vint:
            continue
        ntas = panel.loc[panel["vintage"] == t + 1, "nta_code"]
        cur = p.xs(v, level="vintage").reindex(ntas)
        prev = p.xs(v - 1, level="vintage").reindex(ntas)
        d = pd.DataFrame({"nta_code": ntas.values, "t": t, "cutoff": cutoff.isoformat(), "target_vintage": t + 1,
                          "acs_vintage": v, "acs_age_years": t + 1 - v})
        for c in ACS_FEATURES:
            d[f"{c}_v"] = cur[c].values
            d[f"{c}_vm1"] = prev[c].values
            d[f"{c}_d1"] = d[f"{c}_v"] - d[f"{c}_vm1"]
        renters = cur["renter_hh_total"].values
        for lag, yr in (("t", t), ("tm1", t - 1)):
            cnt = evi.reindex(list(zip(ntas, [yr] * len(ntas)))).values.astype(float) if yr in ev_years \
                else np.full(len(ntas), np.nan)
            d[f"evictions_{lag}"] = cnt
            d[f"eviction_rate_{lag}"] = cnt / renters * 1000
        for lag, yr in (("t", t), ("tm1", t - 1)):
            z = zoi.reindex(list(zip(ntas, [yr] * len(ntas))))
            d[f"zori_{lag}"] = z["zori"].values
            d[f"zori_coverage_{lag}"] = z["zori_coverage"].fillna(0).values
        d["zori_growth"] = d["zori_t"] / d["zori_tm1"] - 1
        tgt = p.xs(t + 1, level="vintage").reindex(ntas)
        d["y"] = tgt[TARGET].values
        d["y_moe"] = tgt[f"{TARGET}_moe"].values
        d["y_persist"] = d[f"{TARGET}_v"]
        d["dy"] = d["y"] - d["y_persist"]
        d["borough"] = tgt["borough"].values
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def persistence_scores(s: pd.DataFrame) -> pd.DataFrame:
    def r2(g):
        return 1 - ((g["y"] - g["y_persist"]) ** 2).sum() / ((g["y"] - g["y"].mean()) ** 2).sum()
    out = s.groupby("t").apply(lambda g: pd.Series({
        "acs_vintage": int(g["acs_vintage"].iloc[0]), "n": len(g), "persistence_r2": r2(g),
        "persistence_rmse": float(np.sqrt(((g["y"] - g["y_persist"]) ** 2).mean())),
        "sd_dy": float(g["dy"].std()), "median_target_se": float((g["y_moe"] / 1.645).median())}),
        include_groups=False)
    return out


def main(argv: list[str] | None = None) -> Path:
    ap = base_parser(__doc__)
    ap.add_argument("--protocol", choices=["primary", "release"], default="primary")
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    log = setup_logging("forecast_samples", get_path(cfg, "logs"), args.log_level)
    proc = get_path(cfg, "processed")
    panel = pd.read_csv(proc / "nta_acs_panel.csv")
    ev = pd.read_csv(proc / "nta_evictions_year.csv")
    zo = pd.read_csv(proc / "nta_zori_year.csv")
    s = build_samples(panel, ev, zo, release_dates(cfg), args.protocol)
    out = proc / f"forecast_samples_{args.protocol}.csv"
    s.to_csv(out, index=False)
    sc = persistence_scores(s)
    log.info("%d samples (%d transitions) -> %s\n%s", len(s), s["t"].nunique(), out, sc.round(4).to_string())
    write_json(get_path(cfg, "metadata") / f"forecast_samples_{args.protocol}_summary.json", {
        "protocol": args.protocol, "n_samples": int(len(s)),
        "transitions": sc.reset_index().round(4).to_dict(orient="records"),
        "release_dates_verified": False,
    })
    return out


if __name__ == "__main__":
    main()
