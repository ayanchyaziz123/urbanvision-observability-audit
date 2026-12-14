"""Light hyperparameter selection on pre-test validation years only (Phase 6).

For every variant, each grid point is trained on rolling folds whose validation year
is <= ``--max-val-year`` (default 2018: folds T = 2017..2019 with training t <= T-2 and
validation year T-1). The score is the mean validation MSE over folds and seeds.
No test-year label (any year > max-val-year) is used. Results that are reported as
clean must use test years > max-val-year.

    python -m src.models.tune [--variants ...] [--max-val-year 2018]
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from src.models.data import load_panel
from src.models.train import VARIANTS, fit_one
from src.utils.config import base_parser, config_from_args, get_path, resolve_path
from src.utils.ledger import write_json
from src.utils.logging_utils import setup_logging

GRID = {"hidden": [32, 64], "dropout": [0.2, 0.4], "weight_decay": [1e-3, 1e-2]}
FIXED = {"lr": 3e-3, "max_epochs": 400, "patience": 40}


def main(argv=None):
    ap = base_parser(__doc__)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--max-val-year", type=int, default=2018)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--protocol", default=None)
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    ev = cfg["evaluation"]
    protocol = args.protocol or ev["protocol"]
    log = setup_logging("tune", get_path(cfg, "logs"), args.log_level)
    p = load_panel(cfg, protocol, ev["first_t"])
    years = np.array(p.years)
    lab = ~np.isnan(p.y)
    folds = []
    for val_year in range(int(years.min()) + 2, args.max_val_year + 1):
        tr = (years <= val_year - 1)[:, None] & lab
        va = (years == val_year)[:, None] & lab
        folds.append((val_year, tr, va))
    log.info("tuning folds (validation years): %s", [f[0] for f in folds])
    grid = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    out, t0 = {}, time.time()
    for variant in args.variants:
        res = []
        for g in grid:
            hp = {**FIXED, **g}
            mses = [fit_one(p, tr, va, va, variant, s, hp, "cpu")[1]["best_val_mse"]
                    for _, tr, va in folds for s in args.seeds]
            res.append({**g, "val_mse": float(np.mean(mses))})
        best = min(res, key=lambda r: r["val_mse"])
        out[variant] = {"best": {**FIXED, **{k: best[k] for k in GRID}}, "grid": res}
        log.info("%-16s best %s val_mse %.6f  [%.0fs]", variant, {k: best[k] for k in GRID}, best["val_mse"],
                 time.time() - t0)
    path = resolve_path("results") / "tables" / f"tuning_{protocol}.json"
    write_json(path, {"max_val_year": args.max_val_year, "validation_years": [f[0] for f in folds],
                      "seeds": args.seeds, "grid": GRID, "fixed": FIXED, "variants": out})
    log.info("-> %s", path)


if __name__ == "__main__":
    main()
