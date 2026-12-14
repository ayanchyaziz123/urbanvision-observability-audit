"""LaTeX tables for paper_c, generated from results/tract_audit/*.csv.

Every number in the manuscript tables comes from this script; edit the CSVs only by
re-running the experiments. Writes paper_c/tables/*.tex.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "tract_audit"
OUT = ROOT / "paper_c" / "tables"
TARGETS = ["log_housing_density", "log_pop_density", "bachelors_plus",
           "log_median_income", "poverty_rate", "rent_burden_50plus"]
NAME = {"log_housing_density": "Housing density", "log_pop_density": "Population density",
        "bachelors_plus": "Bachelor's+", "log_median_income": "Median income",
        "poverty_rate": "Poverty rate", "rent_burden_50plus": "Rent burden $\\geq$50\\%"}
CLS = {"log_housing_density": "P", "log_pop_density": "PD", "bachelors_plus": "S",
       "log_median_income": "S", "poverty_rate": "S", "rent_burden_50plus": "S"}
ENC = ["dinov2-small", "clip", "resnet50", "satlas"]
ENC_NAME = {"dinov2-small": "DINOv2-S", "clip": "CLIP", "resnet50": "ResNet50", "satlas": "Satlas"}


def f(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{x:.{d}f}"
    if float(s) == 0:
        return f"{0:.{d}f}"                      # no "-0.00"
    return s.replace("-", "$-$")


def ci(row, d=2):
    return f"{f(row.est, d)} [{f(row.lo, d)}, {f(row.hi, d)}]"


def write(name, body):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text(body)
    print("wrote", OUT / f"{name}.tex")


def get(M, target, scheme, what):
    r = M[(M.target == target) & (M.scheme == scheme) & (M.what == what) & (M.metric == "r2")]
    return r.iloc[0] if len(r) else None


def table_main():
    M = pd.read_csv(R / "metrics.csv")
    rel = json.loads((R / "reliability.json").read_text())
    lines = []
    for t in TARGETS:
        g = lambda s, w: get(M, t, s, w)  # noqa: E731
        lines.append(" & ".join([
            f"{NAME[t]} ({CLS[t]})", f(rel[t]),
            ci(g("unit5", "image|clip")), ci(g("cluster", "image|clip")), ci(g("cluster", "coord_gp")),
            ci(g("cluster", "coord_gp+image_resid|clip - coord_gp")),
            ci(g("cluster", "census+image_resid|clip - census")),
            ci(g("cluster", "census_lag5+image_resid|clip - census_lag5"))]) + r" \\")
    write("main", "\n".join(lines) + "\n")


def table_encoders():
    M = pd.read_csv(R / "metrics.csv")
    lines = []
    for t in TARGETS:
        cells = [NAME[t]]
        for e in ENC:
            a, b = get(M, t, "unit5", f"image|{e}"), get(M, t, "cluster", f"image|{e}")
            inc = get(M, t, "cluster", f"coord_gp+image_resid|{e} - coord_gp")
            cells += [f(a.est), f(b.est), f(inc.est)]
        lines.append(" & ".join(cells) + r" \\")
    write("encoders", "\n".join(lines) + "\n")


def table_schemes():
    M = pd.read_csv(R / "metrics.csv")
    lines = []
    for t in TARGETS:
        cells = [NAME[t]]
        for s in ["unit5", "group5", "cluster", "borough"]:
            cells.append(f(get(M, t, s, "image|clip").est))
        for s in ["unit5", "group5", "cluster", "borough"]:
            cells.append(f(get(M, t, s, "coord_gp").est))
        lines.append(" & ".join(cells) + r" \\")
    write("schemes", "\n".join(lines) + "\n")


def table_temporal():
    T = pd.read_csv(R / "temporal.csv"); T = T[T.test == "pooled"]
    lines = []
    for t in TARGETS:
        g = T[T.target == t]
        img = g[g.model == "image"].set_index("encoder").r2
        val = lambda m: g[g.model == m].r2.iloc[0]  # noqa: E731
        lines.append(" & ".join([NAME[t], f(img["clip"]), f"{f(img.min())} to {f(img.max())}",
                                 f(val("census_t-1")), f(val("coord_gp")), f(val("train_mean"))]) + r" \\")
    write("temporal", "\n".join(lines) + "\n")


def table_lag():
    L = pd.read_csv(R / "lag_decomposition.csv").set_index("target")
    lines = []
    for t in TARGETS:
        r = L.loc[t]
        lines.append(" & ".join([NAME[t], f(r.gap_r2_lag0_minus_lag5, 3), f(r["max_gap_from_shared_error(E1)"], 3),
                                 f(r.g_overlap, 3), f(r.d_crosswalk, 3), f(r.l_drift_per_year, 4),
                                 f(r.selfcov_drop_k4_to_k5_obs, 4), f(r.selfcov_drop_k4_to_k5_pred_shared_err, 4)]) + r" \\")
    write("lag", "\n".join(lines) + "\n")


def table_fh():
    F = pd.read_csv(R / "fay_herriot.csv")
    covs = ["intercept_only", "coord_gp", "image|clip", "census_lag5", "census_lag5+image_resid|clip"]
    lines = []
    for t in TARGETS:
        g = F[F.target == t].set_index("covariate")
        cells = [NAME[t]] + [f"{f(g.loc[c].gain_empirical)} ({g.loc[c].gain_se:.2f})" for c in covs]
        cells.append(f(g.loc["census_lag5"].gain_model))
        lines.append(" & ".join(cells) + r" \\")
    write("fh", "\n".join(lines) + "\n")


def table_fh_sens():
    S = pd.read_csv(R / "fh_sensitivity.csv")
    lines = []
    for t in TARGETS:
        g = S[(S.target == t) & (S.covariate == "census_lag5")].set_index("c")
        cells = [NAME[t]]
        for c in [0.5, 1.0, 2.0, 4.0]:
            r = g.loc[c]
            e = f(r.gain_emp) + ("$^{\\dagger}$" if r.mse_emp < 0 else "")
            cells.append(f"{e} / {f(r.gain_model)}")
        img = S[(S.target == t) & (S.c == 1.0)].set_index("covariate")
        cells.append(f(img.loc["image|clip"].gain_emp - img.loc["intercept_only"].gain_emp))
        cells.append(f(g.loc[1.0].std_resid_var))
        lines.append(" & ".join(cells) + r" \\")
    write("fh_sens", "\n".join(lines) + "\n")


def table_coverage():
    S = pd.read_csv(R / "coverage_strata.csv")
    D = pd.read_csv(R / "coverage_dose.csv")
    lines = []
    for t in TARGETS:
        cells = [NAME[t]]
        for s in ["1", "2", ">=3"]:
            r = S[(S.target == t) & (S.stratum.astype(str) == s)].iloc[0]
            cells.append(f"{f(r.r2_image)} [{f(r.r2_image_lo)}, {f(r.r2_image_hi)}]")
        for ch in ["1 chip", "2 chips", "all chips"]:
            cells.append(f(D[(D.target == t) & (D.scheme == "cluster") & (D.chips == ch)].r2_image.mean()))
        lines.append(" & ".join(cells) + r" \\")
    write("coverage", "\n".join(lines) + "\n")


def table_ablation():
    A = pd.read_csv(R / "ablation.csv"); A = A[A.metric == "r2"]
    rows = [("A1 gbt head - default(ridge,64,resid)", "Gradient-boosted head $-$ ridge"),
            ("A2 pca16 - default(ridge,64,resid)", "16 PCs $-$ 64 PCs"),
            ("A2 pca32 - default(ridge,64,resid)", "32 PCs $-$ 64 PCs"),
            ("A2 pca128 - default(ridge,64,resid)", "128 PCs $-$ 64 PCs"),
            ("A3 dinov2 cls only - A3 dinov2 cls+mean(default)", "DINOv2 CLS only $-$ CLS+mean"),
            ("A3 dinov2 mean only - A3 dinov2 cls+mean(default)", "DINOv2 mean only $-$ CLS+mean"),
            ("A4 census+image resid(default) - census", "Census + image (residual) $-$ Census"),
            ("A4 census+image direct - A4 census+image resid(default)", "Direct $-$ residual fusion (with Census)"),
            ("A5 k5 coord+image - A5 k5 coord", "Visual increment, 5 blocks"),
            ("A5 k10 coord+image - A5 k10 coord", "Visual increment, 10 blocks (main)"),
            ("A5 k20 coord+image - A5 k20 coord", "Visual increment, 20 blocks")]
    lines = []
    for w, lab in rows:
        cells = [lab]
        for t in TARGETS:
            r = A[(A.target == t) & (A.what == w)].iloc[0]
            star = "" if (r.lo <= 0 <= r.hi) else "$^{*}$"
            cells.append(f(r.est) + star)
        lines.append(" & ".join(cells) + r" \\")
    write("ablation", "\n".join(lines) + "\n")


if __name__ == "__main__":
    table_main(); table_encoders(); table_schemes(); table_temporal(); table_lag(); table_fh()
    table_fh_sens(); table_coverage(); table_ablation()
