"""Figure 2 of the manuscript: study area and NAIP sampling design.

Drawn entirely from the downloaded 2020 NTA boundaries and the NAIP patch table
(data/metadata/patches_naip.geojson). No imagery is needed.

    python scripts/make_fig_study_area.py [--example QN0301] [--out paper/figures/study_area.pdf]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle, ConnectionPatch  # noqa: E402

from src.utils.config import load_config, get_path, study_counties  # noqa: E402

RES, EXCL, EXAMPLE, EDGE = "#b7dfb0", "#c9c9c9", "#1b7a3a", "#5a5a5a"
TYPE_LABEL = {"9": "Parks / open space", "7": "Cemeteries", "6": "Special use",
              "8": "Airports", "5": "Rikers Island"}


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--example", default="QN0301", help="NTA code shown in panel (b)")
    ap.add_argument("--out", default=str(ROOT / "paper/figures/study_area.pdf"))
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    crs = cfg["study_area"]["metric_crs"]
    nta = gpd.read_file(get_path(cfg, "boundaries") / "nta2020.geojson").to_crs(crs)
    nta["ntatype"] = nta["ntatype"].astype(str)
    in_study = nta["countyfips"].astype(str).isin(study_counties(cfg))
    keep = [str(t) for t in cfg["patches"]["keep_nta_types"]]
    study = nta[in_study]
    res = study[study["ntatype"].isin(keep)]
    exc = study[~study["ntatype"].isin(keep)]
    outside = nta[~in_study]

    patches = gpd.read_file(get_path(cfg, "metadata") / "patches_naip.geojson").to_crs(crs)
    ex_nta = res[res["nta2020"] == a.example]
    if ex_nta.empty:
        raise SystemExit(f"{a.example} is not a residential study NTA")
    ex_p = patches[patches["nta_code"] == a.example].sort_values(["grid_row", "grid_col"]).reset_index(drop=True)
    fp = float(cfg["naip"]["footprint_m"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], height_ratios=[1.25, 1], wspace=0.55, hspace=0.32)
    ax = fig.add_subplot(gs[:, 0])
    bx = fig.add_subplot(gs[0, 1])
    cx = fig.add_subplot(gs[1, 1])

    # (a) map
    res.plot(ax=ax, color=RES, edgecolor="white", linewidth=0.25)
    exc.plot(ax=ax, color=EXCL, edgecolor="white", linewidth=0.25)
    if not outside.empty:
        outside.dissolve().plot(ax=ax, facecolor="white", edgecolor=EDGE, hatch="////", linewidth=0.4)
    study.dissolve(by="boroname").boundary.plot(ax=ax, color="#333333", linewidth=0.6)
    ex_nta.plot(ax=ax, color=EXAMPLE, edgecolor=EXAMPLE, linewidth=0.6)
    for name, g in nta.dissolve(by="boroname").iterrows():
        p = g.geometry.representative_point()
        off = {"Manhattan": (-3800, 0), "Staten Island": (0, 0), "Queens": (3500, 0),
               "Brooklyn": (-1500, -1500), "Bronx": (0, 1500)}.get(name, (0, 0))
        lab = name + (" (not included)" if name == "Staten Island" and not outside.empty else "")
        ax.annotate(lab.replace(" (", "\n("), (p.x + off[0], p.y + off[1]), ha="center", va="center",
                    fontsize=7, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#888888", lw=0.5), zorder=10)
    ax.set_axis_off()
    ax.set_aspect("equal")
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    sx, sy = x1 - 0.32 * (x1 - x0), y0 + 0.04 * (y1 - y0)       # 10 km scale bar
    for i in range(2):
        ax.add_patch(Rectangle((sx + i * 5000, sy), 5000, 500, fc="black" if i == 0 else "white", ec="black", lw=0.6))
    for d in (0, 5, 10):
        ax.text(sx + d * 1000, sy + 900, f"{d}", ha="center", fontsize=6.5)
    ax.text(sx + 10900, sy + 250, "km", fontsize=6.5, va="center", ha="left")
    ax.annotate("N", xy=(x1 - 0.06 * (x1 - x0), y1 - 0.02 * (y1 - y0)),
                xytext=(x1 - 0.06 * (x1 - x0), y1 - 0.10 * (y1 - y0)),
                ha="center", fontsize=8, fontweight="bold", arrowprops=dict(arrowstyle="-|>", color="black", lw=1))
    handles = [Patch(fc=RES, ec=EDGE, lw=0.3, label=f"Residential NTAs, used ({len(res)})"),
               Patch(fc=EXCL, ec=EDGE, lw=0.3, label=f"Non-residential NTAs, excluded ({len(exc)})")]
    if not outside.empty:
        handles.append(Patch(fc="white", ec=EDGE, hatch="////", lw=0.4,
                             label=f"Staten Island, not included ({len(outside)})"))
    handles.append(Patch(fc=EXAMPLE, ec=EXAMPLE, label="Example NTA, panel (b)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False, fontsize=6.6,
              title=f"2020 NTAs in study boroughs: {len(study)}", title_fontsize=7)
    ax.set_title("(a) Study area", loc="left", fontsize=9, fontweight="bold")

    # (b) example NTA with its NAIP patch footprints
    ex_nta.plot(ax=bx, color="#eef7ec", edgecolor=EXAMPLE, linewidth=1.2)
    ex_p.plot(ax=bx, facecolor="none", edgecolor="#1f4e9c", linewidth=0.8)
    for i, r in ex_p.iterrows():
        c = r.geometry.centroid
        bx.text(c.x, c.y, str(i + 1), ha="center", va="center", fontsize=5.5, color="#1f4e9c")
    bx.set_axis_off(); bx.set_aspect("equal")
    name = ex_nta.iloc[0]["ntaname"]
    bx.set_title(f"(b) {name} ({a.example}):\n{len(ex_p)} NAIP patches, {fp:.0f} m × {fp:.0f} m",
                 loc="left", fontsize=8, fontweight="bold")
    exy0, exy1 = bx.get_ylim(); exx0, exx1 = bx.get_xlim()
    bx.add_patch(Rectangle((exx1 - 500 - 60, exy0 + 60), 500, 25, fc="black"))
    bx.text(exx1 - 310, exy0 + 130, "500 m", ha="center", fontsize=6)
    c = ex_nta.geometry.iloc[0].centroid
    fig.add_artist(ConnectionPatch(xyA=(c.x, c.y), coordsA=ax.transData, xyB=(0.0, 0.5), coordsB=bx.transAxes,
                                   color=EXAMPLE, lw=0.7, ls="--"))

    # (c) excluded NTAs by type
    counts = exc["ntatype"].map(TYPE_LABEL).value_counts().sort_values()
    cx.barh(counts.index, counts.values, color=EXCL, edgecolor=EDGE, lw=0.4)
    for i, v in enumerate(counts.values):
        cx.text(v + 0.5, i, str(v), va="center", fontsize=7)
    cx.set_xlim(0, counts.max() * 1.18)
    cx.spines[["top", "right"]].set_visible(False)
    cx.tick_params(labelsize=7)
    cx.set_xlabel("Number of NTAs", fontsize=7)
    cx.set_title(f"(c) Excluded NTAs by 2020 NTA type ({len(exc)})", loc="left", fontsize=8, fontweight="bold")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print(f"wrote {out}  residential={len(res)} excluded={len(exc)} outside={len(outside)} example_patches={len(ex_p)}")
    return out


if __name__ == "__main__":
    main()
