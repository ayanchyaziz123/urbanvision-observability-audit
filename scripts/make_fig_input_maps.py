"""Figure 5 of the manuscript: outcome and socioeconomic-input coverage maps.

(a) severe rent burden share (legacy panel, ACS vintage YEAR);
(b) executed residential evictions in calendar YEAR per 1,000 renter households
    (NYC Open Data 6z8x-wfk4 points joined to 2020 NTA polygons; denominator =
    legacy renter_hh_total for YEAR);
(c) share of each NTA's area lying in a ZIP (MODZCTA) with a complete year of
    Zillow ZORI values in YEAR.
Residential NTAs only; others grey, Staten Island omitted.

    python scripts/make_fig_input_maps.py [--year 2019] [--out paper/figures/input_maps.pdf]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils.config import load_config, get_path, study_counties  # noqa: E402


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--year", type=int, default=2019)
    ap.add_argument("--out", default=str(ROOT / "paper/figures/input_maps.pdf"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    crs = cfg["study_area"]["metric_crs"]
    Y = a.year
    keep = [str(t) for t in cfg["patches"]["keep_nta_types"]]

    nta = gpd.read_file(get_path(cfg, "boundaries") / "nta2020.geojson").to_crs(crs)
    nta = nta[nta["countyfips"].astype(str).isin(study_counties(cfg))]
    res = nta[nta["ntatype"].astype(str).isin(keep)].copy()
    other = nta[~nta["ntatype"].astype(str).isin(keep)]

    # (a) outcome
    # Corrected panel from src.preprocessing.build_panel (one row per NTA and vintage).
    panel = pd.read_csv(get_path(cfg, "processed") / "nta_acs_panel.csv")
    py = panel[panel["vintage"] == Y].set_index("nta_code")[["rent_burden_50plus_pct", "renter_hh_total"]] \
        .rename(columns={"rent_burden_50plus_pct": "y", "renter_hh_total": "renters"})
    res = res.merge(py, left_on="nta2020", right_index=True, how="left")

    # (b) evictions
    ev = pd.read_csv(get_path(cfg, "socioeconomic") / "evictions" / "evictions_executed.csv",
                     usecols=["executed_date", "residential_commercial_ind", "latitude", "longitude"])
    ev = ev[(ev["executed_date"].str[:4] == str(Y)) & ev["latitude"].notna()
            & (ev["residential_commercial_ind"].str.lower() == "residential")]
    pts = gpd.GeoDataFrame(ev, geometry=gpd.points_from_xy(ev["longitude"], ev["latitude"]), crs="EPSG:4326").to_crs(crs)
    j = gpd.sjoin(pts, nta[["nta2020", "geometry"]], predicate="within", how="inner")
    counts = j.groupby("nta2020").size()
    res["evictions"] = res["nta2020"].map(counts).fillna(0)
    res["ev_rate"] = res["evictions"] / res["renters"] * 1000
    n_pts, n_in = len(pts), int(len(j))

    # (c) ZORI coverage
    zori = pd.read_csv(get_path(cfg, "socioeconomic") / "zillow" / "zori_zip_annual_nyc.csv")
    covered = set(zori.loc[(zori["year"] == Y) & (zori["n_months"] >= 12), "zip_code"].astype(str).str.zfill(5))
    mz = gpd.read_file(get_path(cfg, "boundaries") / "modzcta.geojson").to_crs(crs)
    mz["covered"] = mz["zcta"].astype(str).apply(lambda s: any(z.strip() in covered for z in s.split(",")))
    cov_union = mz[mz["covered"]].union_all()
    res["zori_cov"] = res.geometry.intersection(cov_union).area / res.geometry.area

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.0))
    specs = [("y", "Blues", f"(a) Severe rent burden share\nACS {Y - 4}–{Y}", None, None),
             ("ev_rate", "Oranges", f"(b) Executed evictions {Y}\nper 1,000 renter households", 0,
              float(res["ev_rate"].quantile(0.98))),
             ("zori_cov", "Purples", f"(c) Share of NTA area with\nZillow rent index in {Y}", 0, 1)]
    for axi, (col, cmap, title, vmin, vmax) in zip(ax, specs):
        other.plot(ax=axi, color="#dddddd", edgecolor="white", linewidth=0.2)
        res.plot(ax=axi, column=col, cmap=cmap, vmin=vmin, vmax=vmax, edgecolor="#9a9a9a", linewidth=0.15,
                 legend=True, missing_kwds={"color": "#bbbbbb", "hatch": "///"},
                 legend_kwds={"orientation": "horizontal", "shrink": 0.75, "pad": 0.02, "aspect": 25})
        axi.set_axis_off(); axi.set_aspect("equal")
        axi.set_title(title, fontsize=7.2, fontweight="bold", loc="left")
        cb = axi.get_figure().axes[-1]
        cb.tick_params(labelsize=6)
    fig.tight_layout(w_pad=1.2)

    stats = {"year": Y, "n_residential": int(len(res)),
             "outcome_missing": int(res["y"].isna().sum()),
             "evictions_points": n_pts, "evictions_in_study_ntas": n_in,
             "evictions_rate_median": float(res["ev_rate"].median()),
             "zori_zips_covered": len(covered),
             "ntas_zero_zori_coverage": int((res["zori_cov"] < 0.01).sum()),
             "ntas_full_zori_coverage": int((res["zori_cov"] > 0.99).sum()),
             "zero_zori_by_borough": res[res["zori_cov"] < 0.01].groupby("boroname").size().to_dict()}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight")
    out.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    print("wrote", out, json.dumps(stats))
    return out


if __name__ == "__main__":
    main()
