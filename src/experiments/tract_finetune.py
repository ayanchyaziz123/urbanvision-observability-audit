"""Fine-tuning ablation: does training the image encoder end-to-end rescue socioeconomic targets?

All main results use frozen encoders + ridge. Here ResNet50 (torchvision IMAGENET1K_V2, the same
starting weights as the frozen run) is fine-tuned end-to-end on the NAIP chips, with one 6-output head
(all targets at once, masked MSE for missing values), and evaluated with the SAME outer holdout as the
paper (default: leave-one-of-10-spatial-blocks-out, `cluster`).

Fairness choices (fixed a priori, never tuned on test blocks):
  * targets are year-demeaned and standardised with training-fold statistics only (the ridge model has
    year dummies); predictions are mapped back with the training-fold year means;
  * a tract-year prediction is the mean of its chip predictions (the frozen pipeline averages chip
    embeddings per tract-year);
  * fixed schedule: 6 epochs, AdamW (backbone lr 1e-4, head lr 1e-3, weight decay 1e-4), cosine decay,
    batch 32, dihedral augmentation (flips / 90-degree rotations), seed 0 per fold;
  * RGB bands only, scaled /255 and ImageNet-normalised exactly as in scripts/extract_embeddings_alt.py.

Per-fold predictions are checkpointed, so an interrupted run resumes where it stopped.
Outputs (results/tract_audit/):
  finetune_oof_<scheme>.csv      unit, vintage, target, y, pred_finetune
  finetune_summary_<scheme>.csv  R2 fine-tuned vs frozen ResNet50 ridge (same rows), tract-block bootstrap CI
  finetune_<scheme>.json         settings, runtime, device

    python -m src.experiments.tract_finetune                       # full run (~4 h on an Apple M2)
    python -m src.experiments.tract_finetune --smoke               # SMOKE TEST ONLY: 1 fold, 1 epoch, 300 chips
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torchvision

from src.experiments.common import outer_folds, out_dir
from src.experiments.tract_framework import load_tract
from src.utils.config import get_path, load_config

TARGETS = ["log_housing_density", "log_pop_density", "bachelors_plus", "log_median_income",
           "poverty_rate", "rent_burden_50plus"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_table(cfg, years=(2021, 2022)) -> pd.DataFrame:
    """One row per tract-year present for any target (same filters as the main audit)."""
    frames = []
    for t in TARGETS:
        d = load_tract(t, "resnet50", years=years, cfg=cfg).d
        frames.append(d[["unit", "vintage", "cluster", "group", "borough", "y"]].rename(columns={"y": t}))
    tab = frames[0]
    for f in frames[1:]:
        tab = tab.merge(f, on=["unit", "vintage", "cluster", "group", "borough"], how="outer")
    return tab.sort_values(["vintage", "unit"]).reset_index(drop=True)


def load_chips(cfg, tab: pd.DataFrame, limit: int | None):
    """uint8 array (n, 3, 224, 224) of RGB chips whose tract-year is in `tab`, plus the row index."""
    pt = pd.read_csv(get_path(cfg, "processed") / "patch_tract.csv", dtype={"geoid": str}).dropna()
    root = get_path(cfg, "raw") / "aerial" / "naip"
    keys = {(u, v): i for i, (u, v) in enumerate(zip(tab.unit, tab.vintage))}
    paths, rows = [], []
    for v in sorted(tab.vintage.unique()):
        for pid, g in zip(pt.patch_id, pt.geoid):
            p = root / str(v) / f"{pid}.tif"
            if (g, v) in keys and p.exists():
                paths.append(p); rows.append(keys[(g, v)])
    if limit:
        sel = np.random.default_rng(0).choice(len(paths), limit, replace=False)
        paths, rows = [paths[i] for i in sel], [rows[i] for i in sel]
    X = np.empty((len(paths), 3, 224, 224), np.uint8)
    for i, p in enumerate(paths):
        with rasterio.open(p) as s:
            X[i] = s.read([1, 2, 3])
    return X, np.array(rows)


def augment(x: torch.Tensor) -> torch.Tensor:
    k = int(torch.randint(0, 4, (1,)))
    x = torch.rot90(x, k, dims=(2, 3))
    return torch.flip(x, dims=(3,)) if bool(torch.randint(0, 2, (1,))) else x


def run_fold(X, chip_row, Y, tr_rows, te_rows, vint, dev, epochs, bs, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    # training-fold year means and SDs, per target
    mu = {}
    Ys = np.full_like(Y, np.nan)
    for v in np.unique(vint):
        m = np.isin(np.arange(len(Y)), tr_rows) & (vint == v)
        mu[v] = np.nanmean(Y[m], axis=0)
    yd = Y - np.stack([mu[v] for v in vint])
    sd = np.nanstd(yd[tr_rows], axis=0)
    Ys = yd / sd
    tr_chips = np.where(np.isin(chip_row, tr_rows))[0]
    te_chips = np.where(np.isin(chip_row, te_rows))[0]

    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = torch.nn.Linear(2048, Y.shape[1])
    m = m.to(dev)
    head = list(m.fc.parameters())
    body = [p for n, p in m.named_parameters() if not n.startswith("fc.")]
    opt = torch.optim.AdamW([{"params": body, "lr": 1e-4}, {"params": head, "lr": 1e-3}], weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(tr_chips) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-4, 1e-3], total_steps=steps, pct_start=0.1)
    Mn, Sd = MEAN.to(dev), STD.to(dev)
    Yt = torch.tensor(Ys, dtype=torch.float32)
    for ep in range(epochs):
        m.train()
        perm = np.random.permutation(tr_chips)
        tot, nb = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            x = torch.from_numpy(X[idx]).to(dev).float().div_(255.0)
            x = augment((x - Mn) / Sd)
            y = Yt[chip_row[idx]].to(dev)
            mask = ~torch.isnan(y)
            out = m(x)
            loss = ((out - torch.nan_to_num(y)) ** 2 * mask).sum() / mask.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += float(loss); nb += 1
        print(f"    epoch {ep + 1}/{epochs}  train loss {tot / max(nb, 1):.3f}", flush=True)
    m.eval()
    preds = np.zeros((len(te_chips), Y.shape[1]), np.float32)
    with torch.inference_mode():
        for i in range(0, len(te_chips), 64):
            idx = te_chips[i:i + 64]
            x = torch.from_numpy(X[idx]).to(dev).float().div_(255.0)
            preds[i:i + len(idx)] = m((x - Mn) / Sd).cpu().numpy()
    P = pd.DataFrame(preds).groupby(chip_row[te_chips]).mean()          # tract-year = mean over its chips
    rows = P.index.to_numpy()
    out = P.to_numpy() * sd + np.stack([mu[v] for v in vint[rows]])
    return rows, out


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def summarise(oof: pd.DataFrame, scheme: str, B: int = 1000) -> pd.DataFrame:
    """R2 of fine-tuned vs frozen ResNet50 ridge on identical rows; tract-block bootstrap (resample tracts)."""
    res = out_dir(sub="tract_audit")
    rows = []
    for t in TARGETS:
        f = pd.read_csv(res / f"oof_{t}.csv", dtype={"unit": str})
        f = f[f.scheme == scheme][["unit", "vintage", "y", "image|resnet50"]]
        d = oof[oof.target == t].merge(f, on=["unit", "vintage"], suffixes=("", "_f"))
        assert np.allclose(d.y, d.y_f), t
        y, a, b = d.y.to_numpy(), d.pred_finetune.to_numpy(), d["image|resnet50"].to_numpy()
        units = d.unit.to_numpy(); uu = np.unique(units)
        ix = {u: np.where(units == u)[0] for u in uu}
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(B):
            s = np.concatenate([ix[u] for u in rng.choice(uu, len(uu))])
            bs.append((r2(y[s], a[s]), r2(y[s], b[s])))
        bs = np.array(bs); dlt = bs[:, 0] - bs[:, 1]
        rows.append({"target": t, "scheme": scheme, "n": len(d),
                     "r2_finetune": r2(y, a), "r2_finetune_lo": np.percentile(bs[:, 0], 2.5),
                     "r2_finetune_hi": np.percentile(bs[:, 0], 97.5),
                     "r2_frozen_resnet50": r2(y, b),
                     "delta": r2(y, a) - r2(y, b), "delta_lo": np.percentile(dlt, 2.5), "delta_hi": np.percentile(dlt, 97.5)})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="cluster", choices=["cluster", "unit5"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="smoke test only: 1 fold, 1 epoch, 300 chips")
    a = ap.parse_args(argv)
    cfg = load_config(None)
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    tab = build_table(cfg)
    X, chip_row = load_chips(cfg, tab, 300 if a.smoke else None)
    Y = tab[TARGETS].to_numpy(np.float64)
    vint = tab.vintage.to_numpy()
    print(f"{len(tab)} tract-years, {len(X)} chips, device {dev}, load {time.time() - t0:.0f}s", flush=True)

    res = out_dir(sub="tract_audit")
    tag = f"_{a.scheme}" + ("_SMOKE" if a.smoke else "")
    ck = res / f"finetune_ckpt{tag}.npz"
    done = dict(np.load(ck, allow_pickle=True)) if ck.exists() else {}
    pred = np.full_like(Y, np.nan)
    for k, v in done.items():
        r = v[:, 0].astype(int); pred[r] = v[:, 1:]
    folds = list(outer_folds(tab, a.scheme))
    for fi, (tr, te) in enumerate(folds):
        if f"f{fi}" in done:
            continue
        tf = time.time()
        print(f"fold {fi + 1}/{len(folds)}: {len(tr)} train / {len(te)} test tract-years", flush=True)
        rows, out = run_fold(X, chip_row, Y, tr, te, vint, dev, 1 if a.smoke else a.epochs, a.bs)
        pred[rows] = out
        done[f"f{fi}"] = np.column_stack([rows, out])
        np.savez(ck, **done)
        print(f"  fold {fi + 1} done in {(time.time() - tf) / 60:.1f} min", flush=True)
        if a.smoke:
            break
    long = []
    for j, t in enumerate(TARGETS):
        ok = ~np.isnan(Y[:, j]) & ~np.isnan(pred[:, j])
        long.append(pd.DataFrame({"unit": tab.unit[ok], "vintage": tab.vintage[ok], "target": t,
                                  "y": Y[ok, j], "pred_finetune": pred[ok, j]}))
    oof = pd.concat(long)
    oof.to_csv(res / f"finetune_oof{tag}.csv", index=False)
    meta = {"scheme": a.scheme, "smoke_test": a.smoke, "epochs": 1 if a.smoke else a.epochs, "batch": a.bs,
            "device": dev, "n_tract_years": len(tab), "n_chips": int(len(X)), "minutes": round((time.time() - t0) / 60, 1),
            "torch": torch.__version__, "weights": "torchvision ResNet50 IMAGENET1K_V2"}
    (res / f"finetune{tag}.json").write_text(json.dumps(meta, indent=2))
    if a.smoke:
        print("SMOKE TEST finished (not a result):", meta)
        return
    S = summarise(oof, a.scheme)
    S.to_csv(res / f"finetune_summary{tag}.csv", index=False)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
