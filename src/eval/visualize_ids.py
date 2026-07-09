"""Contact sheets to eyeball predicted vs GT global-id groupings.

For each tracklet (from tracklets_raw.json, which still has per-frame bboxes),
crop 3 sample frames (first/mid/last) from data/frames/c{cam}/ and lay them out
as one labeled thumbnail strip. Two contact sheets are built with the SAME
thumbnail size and the SAME row width (sized to the larger of the two
groupings), one row per predicted global_id and one row per GT global_id, so a
human can flip between them and see merges (several GT rows collapsing into
one pred row) or splits (one GT row spread across several pred rows) at a
glance, without the layout itself changing between images.
"""
import argparse
import json
import pathlib
from collections import defaultdict

import cv2
from PIL import Image, ImageDraw, ImageFont

THUMB_W, THUMB_H = 60, 120
LABEL_H = 16
ROW_PAD = 4
ROW_LABEL_W = 70


def load_font():
    try:
        return ImageFont.truetype("DejaVuSans.ttf", 11)
    except Exception:
        return ImageFont.load_default()


def load_tracklets(tracklets_path, predictions_path):
    with open(tracklets_path) as f:
        tracklets = json.load(f)
    with open(predictions_path) as f:
        pred_data = json.load(f)
    pred_by_key = {(p["camera_id"], p["local_track_id"]): p["predicted_global_id"]
                   for p in pred_data["predictions"]}
    for t in tracklets:
        t["predicted_global_id"] = pred_by_key[(t["camera_id"], t["local_track_id"])]
    return tracklets


def sample_frames(frames, k=3):
    n = len(frames)
    if n <= k:
        return frames
    return [frames[0], frames[n // 2], frames[n - 1]]


def crop_thumb(frames_dir, cam, frame_entry):
    path = pathlib.Path(frames_dir) / f"c{cam}" / f"{frame_entry['frame']:06d}.jpg"
    img = cv2.imread(str(path))
    if img is None:
        return Image.new("RGB", (THUMB_W, THUMB_H), (40, 40, 40))
    h, w = img.shape[:2]
    x0, y0, x1, y1 = frame_entry["bbox"]
    x0, y0 = max(int(x0), 0), max(int(y0), 0)
    x1, y1 = min(int(x1), w), min(int(y1), h)
    crop = img[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else img
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return Image.fromarray(crop).resize((THUMB_W, THUMB_H))


def build_strip(tracklet, frames_dir, font):
    thumbs = [crop_thumb(frames_dir, tracklet["camera_id"], fe)
              for fe in sample_frames(tracklet["frames"])]
    strip = Image.new("RGB", (THUMB_W * 3, THUMB_H + LABEL_H), (255, 255, 255))
    for i, th in enumerate(thumbs):
        strip.paste(th, (i * THUMB_W, 0))
    draw = ImageDraw.Draw(strip)
    label = f"cam{tracklet['camera_id']} t{tracklet['t_start']:.0f}-{tracklet['t_end']:.0f}"
    draw.text((2, THUMB_H + 2), label, fill=(0, 0, 0), font=font)
    return strip


def build_sheet(tracklets, group_key, frames_dir, font, max_row_width, out_path):
    groups = defaultdict(list)
    for t in tracklets:
        groups[t[group_key]].append(t)
    group_ids = sorted(groups)

    strip_w = THUMB_W * 3
    row_h = THUMB_H + LABEL_H + ROW_PAD
    canvas_w = ROW_LABEL_W + max_row_width * strip_w
    canvas_h = len(group_ids) * row_h + ROW_PAD

    sheet = Image.new("RGB", (canvas_w, canvas_h), (230, 230, 230))
    draw = ImageDraw.Draw(sheet)

    row_sizes = {}
    for row_i, gid in enumerate(group_ids):
        trs = sorted(groups[gid], key=lambda t: t["t_start"])
        y = row_i * row_h + ROW_PAD
        draw.text((4, y + THUMB_H // 2), f"id={gid}", fill=(0, 0, 0), font=font)
        for col_i, tr in enumerate(trs):
            sheet.paste(build_strip(tr, frames_dir, font), (ROW_LABEL_W + col_i * strip_w, y))
        row_sizes[gid] = len(trs)

    sheet.save(out_path)
    return row_sizes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracklets", default="tracklets/tracklets_raw.json")
    ap.add_argument("--predictions", default="results/predictions.json")
    ap.add_argument("--frames-dir", default="data/frames")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    tracklets = load_tracklets(args.tracklets, args.predictions)
    font = load_font()

    groups_pred = defaultdict(list)
    groups_gt = defaultdict(list)
    for t in tracklets:
        groups_pred[t["predicted_global_id"]].append(t)
        groups_gt[t["global_id_gt"]].append(t)
    max_row_width = max(max(len(v) for v in groups_pred.values()),
                         max(len(v) for v in groups_gt.values()))

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_path = out_dir / "id_montage_pred.png"
    gt_path = out_dir / "id_montage_gt.png"
    sizes_pred = build_sheet(tracklets, "predicted_global_id", args.frames_dir, font,
                              max_row_width, pred_path)
    sizes_gt = build_sheet(tracklets, "global_id_gt", args.frames_dir, font,
                            max_row_width, gt_path)

    print(f"wrote {pred_path}: {len(sizes_pred)} rows (predicted global ids)")
    for gid, n in sizes_pred.items():
        print(f"  predicted_global_id={gid}: {n} tracklets")
    print(f"wrote {gt_path}: {len(sizes_gt)} rows (GT global ids)")
    for gid, n in sizes_gt.items():
        print(f"  global_id_gt={gid}: {n} tracklets")


if __name__ == "__main__":
    main()
