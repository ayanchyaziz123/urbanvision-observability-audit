"""Figure 3 of the manuscript: what information is available at a forecast cutoff.

For each forecast cutoff (31 December of year t) the figure shows every ACS
5-year vintage as its survey window plus its public release date, coloured by
whether it was released before the cutoff (usable), after it (not usable), or
is the forecast target (vintage t+1). Actual imagery acquisition spans are read
from the Earth Engine availability probes.

Release dates come from configs/acs_release_dates.yaml. While that file says
`verified: false`, the figure is stamped as such.

    python scripts/make_fig_timeline.py [--cutoffs 2019 2021] [--out paper/figures/timeline.pdf]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from src.utils.config import get_path, load_config, resolve_path  # noqa: E402

USE, NOT, TGT, IMG = "#2e7d4f", "#b9b9b9", "#d9822b", "#3b6fb6"


def release_dates(cfg) -> tuple[dict[int, dt.date], bool]:
    f = resolve_path(cfg["acs"]["release_dates_file"])
    y = yaml.safe_load(Path(f).read_text())
    out = {}
    for v, d in y["release_dates"].items():
        out[int(v)] = dt.date.fromisoformat(d) if d else dt.date(int(v) + 2, 1, 31)  # fallback rule
    return out, bool(y.get("verified", False))


def imagery_spans(cfg) -> dict:
    """Acquisition spans per source, read from the Earth Engine availability probes."""
    meta = get_path(cfg, "metadata")
    out = {}
    s2 = meta / "sentinel2_availability.json"
    if s2.exists():
        c = json.loads(s2.read_text())["composites"]
        out["Sentinel-2 summer"] = [(dt.date.fromisoformat(min(v["acquisition_dates"])),
                                     dt.date.fromisoformat(max(v["acquisition_dates"])), True)
                                    for v in c.values() if v.get("usable") and v.get("acquisition_dates")]
    nb = meta / "naip_availability.json"
    if nb.exists():
        yrs = json.loads(nb.read_text())["years"]
        full = max(v["n_doqq"] for v in yrs.values())
        out["NAIP flights"] = [(dt.date.fromisoformat(v["first_date"]), dt.date.fromisoformat(v["last_date"]),
                                v["n_doqq"] >= 0.8 * full) for v in yrs.values()]
    if not out:
        raise SystemExit("run the --probe-only collectors first: no imagery availability files found")
    return out


def panel(ax, cutoff_year: int, rel: dict, vintages: list[int], imagery: dict, label: str):
    cutoff = dt.date(cutoff_year, 12, 31)
    target = cutoff_year + 1
    usable = [v for v in vintages if rel[v] <= cutoff]
    latest = max(usable) if usable else None
    for i, v in enumerate(vintages):
        y = len(vintages) - i
        if v == target:
            c, alpha = TGT, 1.0
        elif rel[v] <= cutoff:
            c, alpha = USE, 1.0 if v == latest else 0.45
        else:
            c, alpha = NOT, 1.0
        s, e = dt.date(v - 4, 1, 1), dt.date(v, 12, 31)
        ax.barh(y, (e - s).days, left=mdates.date2num(s), height=0.55, color=c, alpha=alpha, edgecolor="none")
        ax.plot([mdates.date2num(e), mdates.date2num(rel[v])], [y, y], color=c, lw=0.8, ls=":", alpha=max(alpha, 0.6))
        ax.plot(mdates.date2num(rel[v]), y, marker="D", ms=4.5, color=c, alpha=max(alpha, 0.6), mec="white", mew=0.5)
        ax.text(mdates.date2num(s) - 25, y, f"ACS {v - 4}–{v}", ha="right", va="center", fontsize=6.5,
                fontweight="bold" if v in (latest, target) else "normal")
    # imagery rows: actual acquisition windows from the availability probes
    first = dt.date(min(vintages) - 4, 1, 1)
    lo, hi = first, dt.date(max(vintages) + 2, 12, 31)
    for yi, (name, spans) in zip((0, -1), imagery.items()):
        for s, e, full in spans:
            if e < lo or s > hi:
                continue
            ok = e <= cutoff
            ax.barh(yi, max((e - s).days, 12), left=mdates.date2num(s), height=0.55,
                    color=(IMG if full else "#9db7dd") if ok else NOT,
                    hatch=None if full else "////", edgecolor="white", lw=0)
        ax.text(mdates.date2num(first) - 25, yi, name, ha="right", va="center", fontsize=6.5)
    # cutoff and "not yet known" shading
    xc = mdates.date2num(cutoff)
    ax.axvline(xc, color="black", lw=1.1)
    ax.axvspan(xc, mdates.date2num(dt.date(max(vintages) + 3, 1, 1)), color="#f1f1f1", zorder=-1)
    ax.text(xc - 40, len(vintages) + 0.85, f"Forecast cutoff\n31 Dec {cutoff_year}", ha="right", va="bottom", fontsize=7,
            fontweight="bold")
    ax.text(xc + 40, len(vintages) + 0.85, "not yet\npublished", ha="left", va="bottom", fontsize=6.5,
            color="#555555", style="italic")
    if latest is not None:
        shared = len(set(range(latest - 4, latest + 1)) & set(range(target - 4, target + 1)))
        note = (f"Latest usable input: ACS {latest - 4}–{latest} (released {rel[latest]:%d %b %Y}).  "
                f"Target: ACS {target - 4}–{target} (released {rel[target]:%d %b %Y}).  "
                f"Shared survey years: {shared} of 5.")
        ax.text(0.0, -0.17, note, transform=ax.transAxes, fontsize=6.6, ha="left", va="top")
    ax.set_ylim(-1.8, len(vintages) + 2.0)
    ax.set_yticks([])
    ax.set_title(label, loc="left", fontsize=8.5, fontweight="bold")
    # year boundaries as ticks, year labels centred on each year
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(plt.NullFormatter())
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=7, bymonthday=1))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(axis="x", which="minor", length=0, labelsize=6.8)
    ax.tick_params(axis="x", which="major", length=3)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_xlim(mdates.date2num(dt.date(min(vintages) - 4, 1, 1)) - 520,
                mdates.date2num(dt.date(max(vintages) + 2, 12, 31)))


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--cutoffs", type=int, nargs="+", default=[2019, 2021])
    ap.add_argument("--out", default=str(ROOT / "paper/figures/timeline.pdf"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    rel, verified = release_dates(cfg)
    imagery = imagery_spans(cfg)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
    fig, axes = plt.subplots(len(a.cutoffs), 1, figsize=(7.2, 2.8 * len(a.cutoffs)))
    axes = [axes] if len(a.cutoffs) == 1 else list(axes)
    for k, (ax, t) in enumerate(zip(axes, a.cutoffs)):
        vint = list(range(t - 4, t + 2))
        why = " (2020 release delayed by COVID-19)" if rel.get(t - 1, dt.date.max) > dt.date(t, 12, 31) else ""
        panel(ax, t, rel, vint, imagery,
              f"({'abcd'[k]}) Forecast issued 31 Dec {t} for ACS vintage {t + 1}{why}")
    handles = [Patch(color=USE, label="ACS survey window, released before cutoff (usable)"),
               Patch(color=NOT, label="ACS survey window, released after cutoff (not usable)"),
               Patch(color=TGT, label="Forecast target"),
               Patch(color=IMG, label="Imagery acquired before cutoff"),
               Patch(fc="#9db7dd", hatch="////", ec="white", label="NAIP, partial coverage"),
               Line2D([], [], marker="D", ls="none", color="#555555", label="Public release date")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6.6, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    if not verified:
        fig.text(0.99, 0.995, "Release dates not yet verified", ha="right", va="top", fontsize=6.5, color="#b00020")
    fig.tight_layout(h_pad=2.6, rect=(0, 0.06, 1, 1))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print(f"wrote {out}  verified={verified}")
    return out


if __name__ == "__main__":
    main()
