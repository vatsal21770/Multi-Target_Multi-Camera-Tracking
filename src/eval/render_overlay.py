"""Render a 2x2-grid overlay video of all 4 cameras with predicted global-id boxes.

Reads tracklets_raw.json (per-frame bboxes) + predictions.json (predicted
global_id per tracklet), draws each tracklet's bbox on every sampled frame
(color-keyed by predicted global_id), and composes the 4 camera views into
one 2x2 grid per frame -> results/overlay.mp4 (~5fps, mp4v). A camera tile
with no frame file on disk for a given sampled frame renders as a black tile
rather than being skipped, so the grid layout and frame count stay
consistent across the whole video.
"""
import argparse
import colorsys
import json
import pathlib
from collections import defaultdict

import cv2
import numpy as np

GRID_LAYOUT = [[0, 1], [2, 3]]  # camera_id per grid cell, row-major


def color_for_id(gid):
    hue = (gid * 0.61803398875) % 1.0  # golden-ratio hue spacing -> visually distinct colors
    r, g, b = colorsys.hsv_to_rgb(hue, 0.65, 0.95)
    return (int(b * 255), int(g * 255), int(r * 255))  # BGR for cv2


def load_boxes(tracklets_path, predictions_path):
    with open(tracklets_path) as f:
        tracklets = json.load(f)
    with open(predictions_path) as f:
        pred_data = json.load(f)
    pred_by_key = {(p["camera_id"], p["local_track_id"]): p["predicted_global_id"]
                   for p in pred_data["predictions"]}

    boxes_by_frame = defaultdict(lambda: defaultdict(list))  # [camera_id][frame] -> [(gid, bbox)]
    for tr in tracklets:
        gid = pred_by_key.get((tr["camera_id"], tr["local_track_id"]))
        if gid is None:
            continue
        for entry in tr["frames"]:
            boxes_by_frame[tr["camera_id"]][entry["frame"]].append((gid, entry["bbox"]))
    return boxes_by_frame


def discover_frame_list(frames_dir, cameras):
    # The canonical "sampled frame" set is whatever extract_frames.py actually wrote to disk --
    # NOT the frames referenced by tracklets, since sampled frames before the first person
    # enters view (or after the last one leaves) have zero active tracklets but are still real
    # sampled frames that should render (with empty/black tiles, not be skipped).
    frames = set()
    for cam in cameras:
        cam_dir = pathlib.Path(frames_dir) / f"c{cam}"
        if cam_dir.exists():
            frames.update(int(p.stem) for p in cam_dir.glob("*.jpg"))
    return sorted(frames)


def find_tile_size(frames_dir, cameras, frame_list):
    for cam in cameras:
        for frame in frame_list:
            img = cv2.imread(str(pathlib.Path(frames_dir) / f"c{cam}" / f"{frame:06d}.jpg"))
            if img is not None:
                return img.shape[1], img.shape[0]  # (w, h)
    return 360, 288


def load_tile(frames_dir, cam, frame, tile_w, tile_h, boxes_by_frame):
    path = pathlib.Path(frames_dir) / f"c{cam}" / f"{frame:06d}.jpg"
    img = cv2.imread(str(path))
    if img is None:
        img = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
    for gid, bbox in boxes_by_frame[cam].get(frame, []):
        x0, y0, x1, y1 = [int(round(v)) for v in bbox]
        color = color_for_id(gid)
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        cv2.putText(img, f"id{gid}", (x0, max(y0 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)
    cv2.putText(img, f"cam{cam}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def compose_grid(frames_dir, frame, tile_w, tile_h, boxes_by_frame):
    rows = [cv2.hconcat([load_tile(frames_dir, cam, frame, tile_w, tile_h, boxes_by_frame)
                          for cam in row])
            for row in GRID_LAYOUT]
    grid = cv2.vconcat(rows)
    cv2.putText(grid, f"frame {frame}", (6, grid.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 255), 1, cv2.LINE_AA)
    return grid


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracklets", default="tracklets/tracklets_raw.json")
    ap.add_argument("--predictions", default="results/predictions.json")
    ap.add_argument("--frames-dir", default="data/frames")
    ap.add_argument("--out", default="results/overlay.mp4")
    ap.add_argument("--fps", type=float, default=5.0)
    args = ap.parse_args()

    cameras = sorted({c for row in GRID_LAYOUT for c in row})
    boxes_by_frame = load_boxes(args.tracklets, args.predictions)
    frame_list = discover_frame_list(args.frames_dir, cameras)
    tile_w, tile_h = find_tile_size(args.frames_dir, cameras, frame_list)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid_w, grid_h = tile_w * len(GRID_LAYOUT[0]), tile_h * len(GRID_LAYOUT)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, args.fps, (grid_w, grid_h))

    for frame in frame_list:
        writer.write(compose_grid(args.frames_dir, frame, tile_w, tile_h, boxes_by_frame))

    writer.release()
    print(f"wrote {len(frame_list)} frames -> {out_path}")


if __name__ == "__main__":
    main()
