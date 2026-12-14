"""Evaluation of saved predictions (Phase 7): intervals, spatial residual structure, tables.

Inputs: results/predictions/{baselines,urbanvision}_<protocol>.csv
  (columns nta_code, t, borough, y, y_persist, yhat, model, seed, split)

1. Split-conformal intervals on the rolling-origin predictions: for test year T the
   interval is yhat +- q, with q the ceil((n+1)(1-alpha))/n empirical quantile of the
   absolute residuals of the same model and seed in year T-1 (its own out-of-sample
   year). Coverage and mean width are reported per year and per borough. Under the
   2020 break exchangeability is doubtful, so no guarantee is claimed.
2. Moran's I of residuals (y - yhat) on the row-standardised NTA graph, per test year,
   with a 999-permutation p-value (seed 0, first model seed).
3. LaTeX main table: skill vs persistence (mean +- sd over seeds), R^2 on the change and
   RMSE, for the temporal, rolling and leave-one-borough-out splits.

    python -m src.evaluation.evaluate [--protocol primary]
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.baselines import summarise
from src.utils.config import base_parser, config_from_args, get_path, resolve_path
from src.utils.ledger import write_json
from src.utils.logging_utils import setup_logging

LABELS = {
    "persistence": "Persistence", "drift": "Persistence + mean change", "ar_change": "AR(1) on change",
    "ridge": "Ridge (tabular)", "lgbm_change": "LightGBM (tabular, change)", "lgbm_level": "LightGBM (tabular, level)",
    "mlp_tab": "MLP (tabular)", "img_only": "Image only", "concat": "Tabular + image, no gate",
    "tab_full": "UrbanVision without imagery", "no_gate": "UrbanVision without gate",
    "no_graph": "UrbanVision without graph", "no_gru": "UrbanVision without GRU",
    "img_shuffled": "UrbanVision, images shuffled across NTAs", "full": "UrbanVision (full)",
    "img_change_only": "Image change only", "change_shuffled": "UrbanVision + image change, shuffled",
    "full_change": "UrbanVision + image change",
}


def conformal(pred: pd.DataFrame, alpha: float) -> pd.DataFrame:
    r = pred[pred["split"].str.startswith("rolling")].copy()
    r["abs_res"] = (r["y"] - r["yhat"]).abs()
    rows = []
    for (m, seed), g in r.groupby(["model", "seed"]):
        years = sorted(g["t"].unique())
        for T in years[1:]:
            cal = g.loc[g["t"] == T - 1, "abs_res"].to_numpy()
            if len(cal) == 0:
                continue
            n = len(cal)
            q = np.quantile(cal, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
            te = g[g["t"] == T]
            cov = (te["abs_res"] <= q)
            rows.append(te[["nta_code", "t", "borough"]].assign(model=m, seed=seed, covered=cov.to_numpy(), width=2 * q))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def morans_i(x: np.ndarray, W: np.ndarray, n_perm: int = 999, seed: int = 0) -> tuple[float, float]:
    z = x - x.mean()
    def stat(v):
        return float(len(v) / W.sum() * (v @ W @ v) / (v @ v))
    i_obs = stat(z)
    rng = np.random.default_rng(seed)
    perm = np.array([stat(rng.permutation(z)) for _ in range(n_perm)])
    p = (1 + (np.abs(perm - perm.mean()) >= abs(i_obs - perm.mean())).sum()) / (n_perm + 1)
    return i_obs, float(p)


def weights(cfg: dict, ntas: list[str]) -> np.ndarray:
    e = pd.read_csv(get_path(cfg, "processed") / "nta_graph_edges.csv")
    idx = {n: i for i, n in enumerate(ntas)}
    W = np.zeros((len(ntas), len(ntas)))
    for s, d in zip(e["src"], e["dst"]):
        if s in idx and d in idx:
            W[idx[s], idx[d]] = 1
    rs = W.sum(1, keepdims=True)
    return W / np.where(rs == 0, 1, rs)


def latex_table(summ: pd.DataFrame, order: list[str]) -> str:
    def cell(r, c, sd=True, d=3):
        if r is None:
            return "--"
        v = f"{r[c]:+.{d}f}" if c == "skill_vs_persistence" else f"{r[c]:.{d}f}"
        return v + (f" $\\pm$ {r[c + '_sd']:.{d}f}" if sd and r.get(c + "_sd", 0) > 0 else "")
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Temporal (test 2022--2023)} & \multicolumn{2}{c}{Rolling origin (2019--2023)} & LOBO \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-6}",
             r"Model & SS & $R^2_{\Delta}$ & SS & $R^2_{\Delta}$ & SS \\", r"\midrule"]
    get = lambda sp, m: (summ[(summ["split"] == sp) & (summ["model"] == m)].iloc[0].to_dict()  # noqa: E731
                         if ((summ["split"] == sp) & (summ["model"] == m)).any() else None)
    for m in order:
        if not (summ["model"] == m).any():
            continue
        t, r, l = get("temporal", m), get("rolling", m), get("lobo", m)
        lines.append(f"{LABELS.get(m, m)} & {cell(t, 'skill_vs_persistence')} & {cell(t, 'r2_change', False)} & "
                     f"{cell(r, 'skill_vs_persistence')} & {cell(r, 'r2_change', False)} & {cell(l, 'skill_vs_persistence')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> Path:
    ap = base_parser(__doc__)
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--sources", nargs="+", default=["baselines", "urbanvision_tuned"],
                    help="prediction files results/predictions/<source>_<protocol>.csv")
    ap.add_argument("--rolling-from", type=int, default=2019,
                    help="report rolling-origin scores only for test years >= this (years after tuning validation)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    ev = cfg["evaluation"]
    protocol = args.protocol or ev["protocol"]
    log = setup_logging("evaluate", get_path(cfg, "logs"), args.log_level)
    res = resolve_path("results")
    frames = []
    for name in args.sources:
        f = res / "predictions" / f"{name}_{protocol}.csv"
        if f.exists():
            frames.append(pd.read_csv(f).assign(source=name))
    pred = pd.concat(frames, ignore_index=True)
    # 'persistence' appears in both sources only if both define it; keep one copy.
    pred = pred.drop_duplicates(["nta_code", "t", "model", "seed", "split"])
    is_roll = pred["split"].str.startswith("rolling")
    alpha = 1 - ev.get("interval_level", 0.9)
    cf = conformal(pred, alpha)                      # calibration may use year rolling_from - 1
    cf = cf[cf["t"] >= args.rolling_from]
    pred = pred[~is_roll | (pred["t"] >= args.rolling_from)]
    summ = summarise(pred)
    cov_year = cf.groupby(["model", "t"]).agg(coverage=("covered", "mean"), width=("width", "mean")).round(4)
    cov_boro = cf.groupby(["model", "borough"]).agg(coverage=("covered", "mean"), width=("width", "mean")).round(4)
    cov_all = cf.groupby("model").agg(coverage=("covered", "mean"), width=("width", "mean")).round(4)

    ntas = sorted(pred["nta_code"].unique())
    W = weights(cfg, ntas)
    mor = []
    rp = pred[pred["split"].str.startswith("rolling") & (pred["seed"] == pred.groupby("model")["seed"].transform("min"))]
    for (m, t), g in rp.groupby(["model", "t"]):
        g = g.set_index("nta_code").reindex(ntas)
        if g["y"].isna().any():
            continue
        i, p = morans_i((g["y"] - g["yhat"]).to_numpy(), W)
        mor.append({"model": m, "t": int(t), "morans_i": round(i, 4), "p_perm": round(p, 4)})
    mor = pd.DataFrame(mor)

    order = list(LABELS)
    tex = latex_table(summ, order)
    (res / "tables").mkdir(parents=True, exist_ok=True)
    sfx = f"{protocol}{args.tag}"
    (res / "tables" / f"main_table_{sfx}.tex").write_text(tex)
    summ.to_csv(res / "tables" / f"all_models_{sfx}.csv", index=False)
    write_json(res / "tables" / f"evaluation_{sfx}.json", {
        "protocol": protocol, "interval_level": 1 - alpha, "sources": args.sources, "rolling_from": args.rolling_from,
        "coverage_overall": json.loads(cov_all.to_json(orient="index")),
        "coverage_by_year": {f"{m}/{t}": v for (m, t), v in cov_year.to_dict(orient="index").items()},
        "coverage_by_borough": {f"{m}/{b}": v for (m, b), v in cov_boro.to_dict(orient="index").items()},
        "morans_i_residuals": mor.to_dict(orient="records"),
    })
    log.info("coverage (nominal %.2f):\n%s", 1 - alpha, cov_all.to_string())
    if len(mor):
        log.info("Moran's I of residuals (median over years):\n%s",
                 mor.groupby("model")[["morans_i", "p_perm"]].median().round(3).to_string())
    log.info("LaTeX table -> %s", res / "tables" / f"main_table_{sfx}.tex")
    return res / "tables" / f"main_table_{sfx}.tex"


if __name__ == "__main__":
    main()
