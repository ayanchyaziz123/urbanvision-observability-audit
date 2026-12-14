"""Frozen DINOv2 embeddings for every NAIP chip (Phase 4, step 3).

Each chip's RGB bands (NIR is not used by the RGB-pretrained backbone) are scaled
to [0, 1], normalised with ImageNet statistics and passed once through a frozen
DINOv2 backbone. Two 384-d vectors are stored per chip, in float16:
  * ``cls``: the class token;
  * ``mean``: the mean of the 16 x 16 patch tokens.
No fine-tuning and no per-year normalisation happen here; per-year normalisation
is applied at training time from training-fold statistics only (audit B7).

Output: data/processed/embeddings/naip_<model>.npz with arrays year, patch_id,
nta_code, cls, mean; and a JSON sidecar with the model name and revision.

    python scripts/extract_embeddings.py [--model facebook/dinov2-small] [--batch 64]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing.image_manifest import read_ledger  # noqa: E402
from src.utils.config import get_path, load_config  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default="facebook/dinov2-small")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="first N chips only (smoke test)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)

    from transformers import AutoModel  # noqa: PLC0415
    model = AutoModel.from_pretrained(a.model).eval().to(a.device)
    revision = getattr(model.config, "_commit_hash", None)

    led = read_ledger(get_path(cfg, "metadata") / "ledger_naip.jsonl").sort_values(["year", "patch_id"])
    if a.limit:
        led = led.head(a.limit)
    n = len(led)
    cls = np.zeros((n, model.config.hidden_size), np.float16)
    mean = np.zeros_like(cls)
    t0 = time.time()
    paths = led["path"].tolist()
    with torch.inference_mode():
        for i in range(0, n, a.batch):
            batch = []
            for p in paths[i:i + a.batch]:
                with rasterio.open(p) as src:
                    batch.append(src.read([1, 2, 3]))
            x = torch.from_numpy(np.stack(batch)).float().div(255.0)
            x = ((x - MEAN) / STD).to(a.device)
            h = model(pixel_values=x).last_hidden_state            # (B, 1 + 256, 384)
            cls[i:i + len(batch)] = h[:, 0].float().cpu().numpy()
            mean[i:i + len(batch)] = h[:, 1:].mean(1).float().cpu().numpy()
            if (i // a.batch) % 20 == 0:
                print(f"{i + len(batch)}/{n} chips, {time.time() - t0:.0f}s", flush=True)

    out_dir = get_path(cfg, "processed") / "embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = a.model.split("/")[-1]
    out = out_dir / f"naip_{tag}.npz"
    np.savez_compressed(out, year=led["year"].to_numpy(int), patch_id=led["patch_id"].to_numpy(str),
                        nta_code=led["nta_code"].to_numpy(str), cls=cls, mean=mean)
    meta = {"model": a.model, "revision": revision, "n_chips": n, "dim": int(cls.shape[1]),
            "input": "RGB uint8 / 255, ImageNet mean/std, 224x224 at 1 m", "device": a.device,
            "seconds": round(time.time() - t0, 1), "finite": bool(np.isfinite(cls).all() and np.isfinite(mean).all())}
    (out_dir / f"naip_{tag}.json").write_text(json.dumps(meta, indent=2))
    print("wrote", out, meta)
    return out


if __name__ == "__main__":
    main()
