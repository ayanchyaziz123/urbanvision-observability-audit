"""Frozen embeddings from alternative encoders for every NAIP chip (experiment 5).

Encoders (all frozen, RGB only, chips 224 x 224 at ~1 m):
  clip     openai/clip-vit-base-patch16 vision tower, pooled output (768-d)
           input: /255, CLIP mean/std
  resnet50 torchvision ResNet50 IMAGENET1K_V2, global-average-pooled (2048-d)
           input: /255, ImageNet mean/std
  satlas   SatlasPretrain aerial Swin-v2-B, single-image weights trained on NAIP
           (https://arxiv.org/abs/2211.15660; weight URL as published in torchgeo 0.10.1,
           Swin_V2_B_Weights.NAIP_RGB_SI_SATLAS), backbone features after final norm,
           global-average-pooled (1024-d); input: /255 (Satlas normalisation)
Output: data/processed/embeddings/naip_<name>.npz with year, patch_id, nta_code, feat (fp16)

    python scripts/extract_embeddings_alt.py --model {clip,resnet50,satlas}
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

CLIP_REV = "57c216476eefef5ab752ec549e440a49ae4ae5f3"
SATLAS_URL = ("https://hf.co/torchgeo/satlas/resolve/081d6607431bf36bdb59c223777cbb267131b8f2/"
              "aerial_swinb_si-e4169eb1.pth")


def build(name, device):
    import torchvision  # noqa: PLC0415
    if name == "clip":
        from transformers import CLIPVisionModel  # noqa: PLC0415
        m = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16", revision=CLIP_REV, use_safetensors=False).eval().to(device)
        mean, std = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
        fwd = lambda x: m(pixel_values=x).pooler_output  # noqa: E731
        rev = getattr(m.config, "_commit_hash", None)
    elif name == "resnet50":
        w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
        m = torchvision.models.resnet50(weights=w).eval().to(device)
        m.fc = torch.nn.Identity()
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        fwd = m
        rev = "torchvision IMAGENET1K_V2"
    elif name == "satlas":
        m = torchvision.models.swin_v2_b(weights=None)
        m.features[0][0] = torch.nn.Conv2d(3, m.features[0][0].out_channels, kernel_size=(4, 4), stride=(4, 4))
        sd = torch.hub.load_state_dict_from_url(SATLAS_URL, progress=True, check_hash=True, weights_only=True)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        assert set(missing) <= {"head.weight", "head.bias"}, missing
        m.head = torch.nn.Identity()
        m = m.eval().to(device)
        mean, std = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
        fwd = m
        rev = SATLAS_URL
    else:
        raise ValueError(name)
    M = torch.tensor(mean).view(1, 3, 1, 1).to(device); S = torch.tensor(std).view(1, 3, 1, 1).to(device)
    return fwd, M, S, rev


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=["clip", "resnet50", "satlas"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = load_config(None)
    fwd, M, S, rev = build(a.model, a.device)
    led = read_ledger(get_path(cfg, "metadata") / "ledger_naip.jsonl").sort_values(["year", "patch_id"])
    if a.limit:
        led = led.head(a.limit)
    paths, n, feats, t0 = led["path"].tolist(), len(led), [], time.time()
    with torch.inference_mode():
        for i in range(0, n, a.batch):
            x = []
            for p in paths[i:i + a.batch]:
                with rasterio.open(p) as src:
                    x.append(src.read([1, 2, 3]))
            x = torch.from_numpy(np.stack(x)).float().div(255.0).to(a.device)
            feats.append(fwd((x - M) / S).float().cpu().numpy().astype(np.float16))
            if (i // a.batch) % 40 == 0:
                print(f"{a.model}: {i + len(x)}/{n} chips, {time.time() - t0:.0f}s", flush=True)
    F = np.concatenate(feats)
    out = get_path(cfg, "processed") / "embeddings" / f"naip_{a.model}.npz"
    np.savez_compressed(out, year=led["year"].to_numpy(int), patch_id=led["patch_id"].to_numpy(str),
                        nta_code=led["nta_code"].to_numpy(str), feat=F)
    meta = {"model": a.model, "revision": rev, "n_chips": n, "dim": int(F.shape[1]), "device": a.device,
            "seconds": round(time.time() - t0, 1), "finite": bool(np.isfinite(F.astype(np.float32)).all())}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print("wrote", out, meta)


if __name__ == "__main__":
    main()
