"""Train and evaluate UrbanVision variants (Phase 5-6).

Splits (same definitions as src.models.baselines):
  temporal   train t < min(val_t), early-stop on val_t, test on test_t
  rolling    for each T >= rolling_first_test: train t <= T-2, early-stop on T-1, test on T
  lobo       hold out one borough: train other boroughs t < min(val_t), early-stop on their val_t,
             test the held-out borough on test_t. Held-out nodes stay in the graph with their
             admissible features, but their labels never enter a loss (inductive).

Variants
  full            tabular + image, reliability gate, GATv2, GRU
  no_gate         gate replaced by the availability mask
  no_graph        without GATv2
  no_gru          last-state (no recurrence)
  tab_full        tabular only, with graph and GRU (does imagery add anything?)
  mlp_tab         tabular only, no graph, no GRU (MLP baseline)
  img_only        image only, no graph, no GRU (persistence-anchored)
  concat          tabular + image, no gate, no graph, no GRU
  img_shuffled    full model, image embeddings permuted across NTAs within each year
                  (control: is the image gain neighbourhood-specific?)
  full_change     full model; chip input = [latest flight, latest minus previous flight, has_prev]
  change_shuffled full_change with images permuted across NTAs (control)
  img_change_only image change only, no tabular, no graph, no GRU

Training: full-batch Adam, MSE on the level y, weight decay, early stopping on the
validation node-years. Feature scaling is fitted on training node-years only.

    python -m src.models.train [--splits temporal rolling lobo] [--variants ...] [--seeds 0 1 2]
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluation.metrics import scores
from src.models.baselines import summarise
from src.models.data import load_panel, tab_transform, to_torch
from src.models.urbanvision import UrbanVision, UVConfig
from src.utils.config import base_parser, config_from_args, get_path, resolve_path, set_seed
from src.utils.ledger import write_json
from src.utils.logging_utils import setup_logging

VARIANTS = {
    "full": {},
    "no_gate": {"gate": False},
    "no_graph": {"graph": False},
    "no_gru": {"gru": False},
    "tab_full": {"use_img": False},
    "mlp_tab": {"use_img": False, "graph": False, "gru": False},
    "img_only": {"use_tab": False, "graph": False, "gru": False},
    "concat": {"gate": False, "graph": False, "gru": False},
    "img_shuffled": {},
    "full_change": {"img_mode": "both"},
    "change_shuffled": {"img_mode": "both"},
    "img_change_only": {"img_mode": "change", "use_tab": False, "graph": False, "gru": False},
}
SHUFFLED = {"img_shuffled", "change_shuffled"}


def splits(p, ev: dict, which: list[str]):
    years = np.array(p.years)
    lab = ~np.isnan(p.y)
    yr = lambda cond: (cond[:, None] & lab)  # noqa: E731
    val_t, test_t = ev["temporal"]["val_t"], ev["temporal"]["test_t"]
    if "temporal" in which:
        yield "temporal", yr(years < min(val_t)), yr(np.isin(years, val_t)), yr(np.isin(years, test_t))
    if "rolling" in which:
        for T in range(ev.get("rolling_first_test", 2017), int(years.max()) + 1):
            yield f"rolling:{T}", yr(years <= T - 2), yr(years == T - 1), yr(years == T)
    if "lobo" in which:
        for b in sorted(set(p.borough)):
            out = (p.borough == b)[None, :]
            yield (f"lobo:{b}", yr(years < min(val_t)) & ~out, yr(np.isin(years, val_t)) & ~out,
                   yr(np.isin(years, test_t)) & out)


def fit_one(p, tr, va, te, variant: str, seed: int, hp: dict, device: str):
    set_seed(seed)
    b = to_torch(p, tab_transform(p.tab, tr), device)
    cfg = UVConfig(d_tab=b["tab"].shape[-1], d_img=b["chips"].shape[-1], **VARIANTS[variant],
                   hidden=hp["hidden"], dropout=hp["dropout"])
    model = UrbanVision(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    shuffle = None
    if variant in SHUFFLED:
        g = torch.Generator().manual_seed(1000 + seed)
        shuffle = torch.randperm(len(p.ntas), generator=g).to(device)
    trm, vam = torch.as_tensor(tr, device=device), torch.as_tensor(va, device=device)
    best, best_state, bad, epoch = np.inf, None, 0, 0
    for epoch in range(hp["max_epochs"]):
        model.train()
        yhat, _ = model(b, train=True, img_shuffle=shuffle)
        loss = ((yhat - b["y"])[trm] ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.eval()
        with torch.no_grad():
            yv, _ = model(b, img_shuffle=shuffle)
            v = float(((yv - b["y"])[vam] ** 2).mean())
        if v < best - 1e-9:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        yhat, gates = model(b, img_shuffle=shuffle)
    yhat = yhat.cpu().numpy()
    ti, ni = np.where(te)
    out = pd.DataFrame({"nta_code": np.array(p.ntas)[ni], "t": np.array(p.years)[ti], "borough": p.borough[ni],
                        "y": p.y[ti, ni], "y_persist": p.y_persist[ti, ni], "yhat": yhat[ti, ni]})
    if "img" in gates:
        out["gate_img"] = gates["img"].cpu().numpy()[ti, ni]
    return out, {"best_val_mse": best, "epochs": epoch + 1}


def main(argv: list[str] | None = None) -> Path:
    ap = base_parser(__doc__)
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--splits", nargs="+", default=["temporal", "rolling", "lobo"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="urbanvision")
    ap.add_argument("--hp-file", default=None, help="tuning JSON from src.models.tune (per-variant settings)")
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    ev = cfg["evaluation"]
    protocol = args.protocol or ev["protocol"]
    seeds = args.seeds if args.seeds is not None else ev["seeds"]
    hp = {"hidden": 64, "dropout": 0.2, "lr": 3e-3, "weight_decay": 1e-3, "max_epochs": 400, "patience": 40,
          **cfg.get("model", {})}
    log = setup_logging("train", get_path(cfg, "logs"), args.log_level)
    tuned = json.loads(Path(args.hp_file).read_text())["variants"] if args.hp_file else {}
    torch.set_num_threads(max(1, torch.get_num_threads()))
    p = load_panel(cfg, protocol, ev["first_t"])
    log.info("panel: %d cutoffs x %d NTAs, %d tabular features, chips %s", len(p.years), len(p.ntas),
             len(p.feats), p.chips.shape)
    preds, runs = [], []
    t0 = time.time()
    for split, tr, va, te in splits(p, ev, args.splits):
        for variant in args.variants:
            for seed in seeds:
                hpv = {**hp, **tuned.get(variant, {}).get("best", {})}
                out, info = fit_one(p, tr, va, te, variant, seed, hpv, args.device)
                preds.append(out.assign(model=variant, seed=seed, split=split))
                sc = scores(out["y"], out["yhat"], out["y_persist"])
                runs.append({"split": split, "model": variant, "seed": seed, **info,
                             "skill_vs_persistence": sc["skill_vs_persistence"]})
            r = [x for x in runs if x["split"] == split and x["model"] == variant]
            log.info("%-14s %-13s skill %+.4f (sd %.4f) epochs %s  [%.0fs]", split, variant,
                     np.mean([x["skill_vs_persistence"] for x in r]), np.std([x["skill_vs_persistence"] for x in r]),
                     [x["epochs"] for x in r], time.time() - t0)
    pred = pd.concat(preds, ignore_index=True)
    res = resolve_path("results")
    (res / "predictions").mkdir(parents=True, exist_ok=True)
    (res / "tables").mkdir(parents=True, exist_ok=True)
    pred.to_csv(res / "predictions" / f"{args.tag}_{protocol}.csv", index=False)
    summ = summarise(pred)
    out = res / "tables" / f"{args.tag}_{protocol}.csv"
    summ.to_csv(out, index=False)
    rolling = pred[pred["split"].str.startswith("rolling")]
    roll = {} if rolling.empty else rolling.groupby(["model", "t", "seed"]).apply(
        lambda g: scores(g["y"], g["yhat"], g["y_persist"])["skill_vs_persistence"], include_groups=False) \
        .groupby(["model", "t"]).mean().unstack("t").round(4)
    write_json(res / "tables" / f"{args.tag}_{protocol}.json", {
        "protocol": protocol, "hyperparameters": hp, "hp_file": args.hp_file,
        "tuned": {k: v["best"] for k, v in tuned.items()}, "seeds": seeds, "splits": args.splits,
        "summary": json.loads(summ.round(5).to_json(orient="records")), "runs": runs,
        "rolling_skill_by_year": {} if len(roll) == 0 else json.loads(roll.to_json(orient="index")),
        "note": "Newly evaluated forecasting results; skill is relative to persistence on the same information set.",
    })
    cols = ["split", "model", "n", "skill_vs_persistence", "skill_vs_persistence_sd", "r2_change", "rmse"]
    log.info("summary:\n%s", summ[cols].round(4).to_string(index=False))
    if len(roll):
        log.info("rolling skill by test year:\n%s", roll.to_string())
    return out


if __name__ == "__main__":
    main()
