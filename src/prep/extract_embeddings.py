"""Crop tracklet bboxes from extracted frames, embed with OSNet, pool per tracklet.

Reads tracklets/tracklets_raw.json (has "frames": [{"frame","bbox"}, ...]),
crops each bbox (optionally padded, --pad) from data/frames/c{cam}/{frame:06d}.jpg,
runs OSNet (osnet_x1_0, Market1501-pretrained) over all crops, pools the raw
per-crop features per tracklet (--pool mean|median, default median -- more
robust to the occasional bad crop than mean), L2-normalizes once, and writes
tracklets/tracklets.json with the same fields minus "frames" plus a 512-d
"embedding".

Device/precision always come from src/utils/device.py so this runs unchanged on
CPU, a desktop GPU, or a Jetson.
"""
import argparse
import json
import pathlib
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from src.utils.device import get_device, default_dtype, device_report  # noqa: E402
from torchreid.utils import FeatureExtractor  # noqa: E402

MARKET1501_GDRIVE_ID = "1vduhq5DpN2q1g4fYEZfPI17MJeh9qyrA"


def ensure_weights(weights_path):
    weights_path = pathlib.Path(weights_path)
    if weights_path.exists():
        return str(weights_path)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    import gdown
    print(f"downloading osnet_x1_0 Market1501 weights -> {weights_path}")
    gdown.download(id=MARKET1501_GDRIVE_ID, output=str(weights_path), quiet=False)
    return str(weights_path)


def build_extractor(weights_path, device, dtype):
    extractor = FeatureExtractor(
        model_name="osnet_x1_0",
        model_path=weights_path,
        image_size=(256, 128),  # (H, W) -> 128x256 (WxH) crops as CLAUDE.md specifies
        device=str(device),
        verbose=False,
    )
    model = extractor.model
    if dtype == torch.float16:
        model = model.half()
    model.eval()
    return model, extractor.preprocess


def load_frame_cached(cache, frames_dir, camera_id, frame):
    key = (camera_id, frame)
    if key not in cache:
        path = pathlib.Path(frames_dir) / f"c{camera_id}" / f"{frame:06d}.jpg"
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"could not read {path}")
        cache[key] = img
    return cache[key]


def crop_bbox(img, bbox, pad=0.0):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = bbox
    if pad:
        bw, bh = x1 - x0, y1 - y0
        x0, x1 = x0 - bw * pad, x1 + bw * pad
        y0, y1 = y0 - bh * pad, y1 + bh * pad
    x0, y0 = max(int(round(x0)), 0), max(int(round(y0)), 0)
    x1, y1 = min(int(round(x1)), w), min(int(round(y1)), h)
    if x1 <= x0 or y1 <= y0:
        return None
    crop = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    return Image.fromarray(crop)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracklets", default="tracklets/tracklets_raw.json")
    ap.add_argument("--frames-dir", default="data/frames")
    ap.add_argument("--out", default="tracklets/tracklets.json")
    ap.add_argument("--weights", default="weights/osnet_x1_0_market1501.pth")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--pool", choices=["mean", "median"], default="median",
                     help="pool per-frame crop embeddings into one tracklet embedding")
    ap.add_argument("--pad", type=float, default=0.12,
                     help="pad each bbox by this fraction of its own width/height on all "
                          "sides before cropping, then clip to the frame; 0 disables padding")
    ap.add_argument("--benchmark", action="store_true",
                     help="time ms/crop, crops/sec, and peak GPU memory")
    ap.add_argument("--dtype", choices=["auto", "fp32", "fp16"], default="auto",
                     help="override device.py's default_dtype (auto); for benchmarking a "
                          "specific precision explicitly, e.g. fp32 vs fp16 on the same GPU")
    args = ap.parse_args()

    device = get_device()
    if args.dtype == "auto":
        dtype = default_dtype(device)
    else:
        dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    weights_path = ensure_weights(args.weights)
    model, preprocess = build_extractor(weights_path, device, dtype)
    print(f"loaded osnet_x1_0 (Market1501) on {device} ({dtype}), pool={args.pool}, pad={args.pad}")

    with open(args.tracklets) as f:
        tracklets = json.load(f)

    frame_cache = {}
    jobs = []  # (tracklet_idx, PIL crop)
    n_dropped = 0
    for t_idx, tr in enumerate(tracklets):
        for entry in tr["frames"]:
            img = load_frame_cached(frame_cache, args.frames_dir, tr["camera_id"], entry["frame"])
            crop = crop_bbox(img, entry["bbox"], pad=args.pad)
            if crop is None:
                n_dropped += 1
                continue
            jobs.append((t_idx, crop))
    print(f"built {len(jobs)} crops from {len(tracklets)} tracklets ({n_dropped} dropped)")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_indices = [j[0] for j in jobs]
    pil_images = [j[1] for j in jobs]
    all_embeds = []
    warmup_batches = 2 if args.benchmark else 0
    total_time, total_crops = 0.0, 0
    for batch_i, start in enumerate(range(0, len(pil_images), args.batch_size)):
        batch = pil_images[start:start + args.batch_size]
        t0 = time.perf_counter()
        tensors = torch.stack([preprocess(im) for im in batch], dim=0).to(device=device, dtype=dtype)
        with torch.no_grad():
            out = model(tensors)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        all_embeds.append(out.float().cpu().numpy())
        if batch_i >= warmup_batches:
            total_time += dt
            total_crops += len(batch)

    all_embeds = (np.concatenate(all_embeds, axis=0) if all_embeds
                  else np.zeros((0, 512), dtype=np.float32))

    embeds_per_tracklet = defaultdict(list)
    for t_idx, emb in zip(t_indices, all_embeds):
        embeds_per_tracklet[t_idx].append(emb)

    out_tracklets = []
    n_empty = 0
    for t_idx, tr in enumerate(tracklets):
        embs = embeds_per_tracklet.get(t_idx)
        if not embs:
            n_empty += 1
            continue
        stacked = np.stack(embs, axis=0)
        pooled = np.median(stacked, axis=0) if args.pool == "median" else np.mean(stacked, axis=0)
        norm = np.linalg.norm(pooled)
        if norm > 1e-9:
            pooled = pooled / norm
        out_tr = {k: v for k, v in tr.items() if k != "frames"}
        out_tr["embedding"] = pooled.astype(np.float32).tolist()
        out_tracklets.append(out_tr)
    if n_empty:
        print(f"[warn] {n_empty} tracklets had zero valid crops and were dropped")

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out_tracklets, f, indent=2)
    print(f"wrote {len(out_tracklets)} tracklets with embeddings -> {out_path}")

    if args.benchmark:
        ms_per_crop = (total_time / total_crops) * 1000 if total_crops else float("nan")
        crops_per_sec = total_crops / total_time if total_time > 0 else float("nan")
        peak_mem_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                        if device.type == "cuda" else None)
        report = device_report()
        print("\n--- benchmark ---")
        print(json.dumps(report, indent=2))
        print(f"crops timed: {total_crops} (after {warmup_batches} warm-up batches)")
        print(f"ms/crop: {ms_per_crop:.3f}")
        print(f"crops/sec: {crops_per_sec:.1f}")
        print(f"peak GPU mem: {peak_mem_mb:.1f} MB" if peak_mem_mb is not None else "peak GPU mem: n/a (cpu)")
        # machine-parseable summary line for scripts/benchmark.sh
        print("BENCHMARK_JSON:" + json.dumps({
            "device": device.type,
            "gpu_name": report.get("gpu_name"),
            "jetson": report["jetson"],
            "precision": "fp16" if dtype == torch.float16 else "fp32",
            "ms_per_crop": ms_per_crop,
            "crops_per_sec": crops_per_sec,
            "peak_gpu_mem_mb": peak_mem_mb,
        }))


if __name__ == "__main__":
    main()
