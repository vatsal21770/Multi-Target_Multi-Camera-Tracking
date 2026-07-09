"""Build per-camera tracklets from EPFL laboratory-6p GT + calibration.

GT quirks (see CLAUDE.md inspection notes): line 1 is a lone format-version
"1", header is line 2, and row index == real video frame index (the header's
"step" field is fps, not a row stride).

Calibration quirk: cams 0 and 1 have both a ground-plane and a head-plane
homography; cams 2 and 3 only have a ground-plane homography (their "head
plane" entry is a placeholder scalar, not a matrix). To get a bbox height on
every camera with one code path, we fit a linear height model
h(y) = a*y + b (pixel height vs. foot y-coordinate) from cams 0/1 -- where we
can measure real head-vs-foot pixel height via both homographies -- and use
the mean (a, b) of cams 0/1 as the default model for cams 2/3.
"""
import argparse
import json
import pathlib
import re
from collections import defaultdict

import cv2
import numpy as np

GRID_W, GRID_H = 56, 56
TV_ORIGIN = (0.0, 0.0)
TV_DIMS = (358.0, 360.0)
FPS = 25.0


def parse_gt(gt_path):
    with open(gt_path) as f:
        lines = f.readlines()
    header_vals = [int(x) for x in lines[1].split()]
    n_frames, n_people, grid_w, grid_h, step, first_frame, last_frame = header_vals
    header = dict(n_frames=n_frames, n_people=n_people, grid_w=grid_w, grid_h=grid_h,
                  step=step, first_frame=first_frame, last_frame=last_frame)
    data = [[int(x) for x in line.split()] for line in lines[2:]]
    assert len(data) == n_frames, f"expected {n_frames} data rows, got {len(data)}"
    return header, data


def grid_to_tv(pos, grid_w=GRID_W, grid_h=GRID_H, tv_origin=TV_ORIGIN, tv_dims=TV_DIMS):
    ox, oy = tv_origin
    tw, th = tv_dims
    gx, gy = pos % grid_w, pos // grid_w
    tv_x = (gx + 0.5) * (tw / grid_w) + ox
    tv_y = (gy + 0.5) * (th / grid_h) + oy
    return tv_x, tv_y


def _read_matrix(lines, start):
    rows, i = [], start
    while len(rows) < 3:
        if lines[i]:
            rows.append([float(x) for x in lines[i].split()])
        i += 1
    return np.array(rows, dtype=np.float64), i


def _read_scalar(lines, start):
    i = start
    while not lines[i]:
        i += 1
    return float(lines[i].split()[0]), i + 1


def parse_calibration(calib_path):
    with open(calib_path) as f:
        lines = [l.strip() for l in f.readlines()]
    cams = {}
    cam_id = None
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        m = re.match(r'#\s*Camera\s+(\d+)', line)
        if m:
            cam_id = int(m.group(1))
            cams[cam_id] = {"has_head_H": False, "H_head": None}
            i += 1
            continue
        if line.startswith('# Ground plane homography'):
            mat, i = _read_matrix(lines, i + 1)
            cams[cam_id]["H_ground"] = mat
            continue
        if line.startswith('# Head plane homography'):
            mat, i = _read_matrix(lines, i + 1)
            cams[cam_id]["H_head"] = mat
            cams[cam_id]["has_head_H"] = True
            continue
        if line.startswith('# Head plane height'):
            val, i = _read_scalar(lines, i + 1)
            cams[cam_id]["head_height_scalar"] = val
            continue
        i += 1
    return cams


def project(H_inv, tv_x, tv_y):
    v = H_inv @ np.array([tv_x, tv_y, 1.0])
    w = v[2]
    if abs(w) < 1e-9:
        return None
    return v[0] / w, v[1] / w


def fit_height_model(H_ground_inv, H_head_inv, img_w, img_h):
    ys, hs = [], []
    for pos in range(GRID_W * GRID_H):
        tv_x, tv_y = grid_to_tv(pos)
        foot = project(H_ground_inv, tv_x, tv_y)
        head = project(H_head_inv, tv_x, tv_y)
        if foot is None or head is None:
            continue
        fx, fy = foot
        _, hy = head
        h = fy - hy
        if h <= 1.0 or not (0 <= fx < img_w and 0 <= fy < img_h):
            continue
        ys.append(fy)
        hs.append(h)
    a, b = np.polyfit(np.array(ys), np.array(hs), 1)
    return float(a), float(b), len(ys)


def make_bbox(H_ground_inv, height_model, tv_x, tv_y, img_w, img_h):
    foot = project(H_ground_inv, tv_x, tv_y)
    if foot is None:
        return None
    cx, bottom = foot
    a, b = height_model
    h = a * bottom + b
    if h <= 1.0:
        return None
    top = bottom - h
    half_w = 0.20 * h
    x0, x1 = max(cx - half_w, 0.0), min(cx + half_w, img_w)
    y0, y1 = max(top, 0.0), min(bottom, img_h)
    if x1 <= x0 or y1 <= y0:
        return None
    return [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]


def zone_label(x, img_w):
    if x < img_w / 3:
        return 'L'
    if x < 2 * img_w / 3:
        return 'C'
    return 'R'


def group_into_tracklets(frame_bbox_list, stride, gap_tolerance):
    max_gap = stride * (gap_tolerance + 1)
    tracklets, current, prev_frame = [], [], None
    for frame, bbox in frame_bbox_list:
        if prev_frame is not None and (frame - prev_frame) > max_gap:
            tracklets.append(current)
            current = []
        current.append((frame, bbox))
        prev_frame = frame
    if current:
        tracklets.append(current)
    return tracklets


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gt", default="data/gt/gt_lab_6p.txt")
    ap.add_argument("--calib", default="data/calib/calibration-6p.txt")
    ap.add_argument("--frames-dir", default="data/frames")
    ap.add_argument("--out", default="tracklets/tracklets_raw.json")
    ap.add_argument("--overlay-dir", default="results/projection_check")
    ap.add_argument("--cameras", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--stride", type=int, default=25)
    ap.add_argument("--gap-tolerance", type=int, default=2,
                     help="max consecutive missed samples before a new tracklet starts")
    args = ap.parse_args()

    header, data = parse_gt(args.gt)
    print(f"GT header: {header}")
    cams_calib = parse_calibration(args.calib)

    img_dims = {}
    for cam in args.cameras:
        sample_frame = pathlib.Path(args.frames_dir) / f"c{cam}" / "000000.jpg"
        img = cv2.imread(str(sample_frame))
        if img is None:
            raise RuntimeError(f"could not read {sample_frame} to determine image size")
        img_dims[cam] = (img.shape[1], img.shape[0])  # (w, h)

    H_ground_inv = {c: np.linalg.inv(cams_calib[c]["H_ground"]) for c in args.cameras}
    H_head_inv = {c: np.linalg.inv(cams_calib[c]["H_head"])
                  for c in args.cameras if cams_calib[c]["has_head_H"]}

    fitted = {}
    for c in args.cameras:
        if c in H_head_inv:
            w, h = img_dims[c]
            a, b, n_pts = fit_height_model(H_ground_inv[c], H_head_inv[c], w, h)
            fitted[c] = (a, b, n_pts)
    if not fitted:
        raise RuntimeError("no camera has a head-plane homography to fit a height model from")
    mean_a = float(np.mean([v[0] for v in fitted.values()]))
    mean_b = float(np.mean([v[1] for v in fitted.values()]))

    height_model = {}
    for c in args.cameras:
        if c in fitted:
            height_model[c] = (fitted[c][0], fitted[c][1])
        else:
            height_model[c] = (mean_a, mean_b)

    print("Fitted height model h(y) = a*y + b:")
    for c in args.cameras:
        a, b = height_model[c]
        src = f"fit, n={fitted[c][2]} pts" if c in fitted else "mean of cams with head-H"
        print(f"  cam {c}: a={a:.5f} b={b:.3f}  ({src})")

    sampled_rows = list(range(0, header["n_frames"], args.stride))

    tracklets_out = []
    overlay_candidates = {}  # cam -> (frame, [(person_id, bbox), ...]) with most boxes

    for cam in args.cameras:
        img_w, img_h = img_dims[cam]
        tracks = defaultdict(list)  # person_id -> [(frame, bbox), ...]
        for row_idx in sampled_rows:
            row = data[row_idx]
            boxes_this_frame = []
            for person_id, pos in enumerate(row):
                if pos < 0:
                    continue
                tv_x, tv_y = grid_to_tv(pos)
                bbox = make_bbox(H_ground_inv[cam], height_model[cam], tv_x, tv_y, img_w, img_h)
                if bbox is None:
                    continue
                tracks[person_id].append((row_idx, bbox))
                boxes_this_frame.append((person_id, bbox))
            if boxes_this_frame:
                best = overlay_candidates.get(cam)
                if best is None or len(boxes_this_frame) > len(best[1]):
                    overlay_candidates[cam] = (row_idx, boxes_this_frame)

        local_track_id = 0
        n_tracklets_cam = 0
        for person_id in sorted(tracks):
            frame_bbox_list = sorted(tracks[person_id], key=lambda t: t[0])
            for group in group_into_tracklets(frame_bbox_list, args.stride, args.gap_tolerance):
                frames = [{"frame": f, "bbox": b} for f, b in group]
                first_bbox, last_bbox = group[0][1], group[-1][1]
                entry_x = (first_bbox[0] + first_bbox[2]) / 2
                exit_x = (last_bbox[0] + last_bbox[2]) / 2
                tracklets_out.append({
                    "camera_id": cam,
                    "local_track_id": local_track_id,
                    "global_id_gt": person_id,
                    "t_start": group[0][0] / FPS,
                    "t_end": group[-1][0] / FPS,
                    "entry_zone": f"C{cam}_{zone_label(entry_x, img_w)}",
                    "exit_zone": f"C{cam}_{zone_label(exit_x, img_w)}",
                    "n_frames": len(frames),
                    "frames": frames,
                })
                local_track_id += 1
                n_tracklets_cam += 1
        print(f"camera {cam}: {n_tracklets_cam} tracklets")

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(tracklets_out, f, indent=2)
    print(f"wrote {len(tracklets_out)} tracklets -> {out_path}")

    overlay_dir = pathlib.Path(args.overlay_dir)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (0, 255, 255), (255, 0, 255), (255, 255, 0)]
    for cam in args.cameras:
        if cam not in overlay_candidates:
            print(f"  [warn] no valid boxes to overlay for camera {cam}")
            continue
        frame_idx, boxes = overlay_candidates[cam]
        img_path = pathlib.Path(args.frames_dir) / f"c{cam}" / f"{frame_idx:06d}.jpg"
        img = cv2.imread(str(img_path))
        for person_id, bbox in boxes:
            x0, y0, x1, y1 = [int(round(v)) for v in bbox]
            color = colors[person_id % len(colors)]
            cv2.rectangle(img, (x0, y0), (x1, y1), color, 1)
            cv2.putText(img, str(person_id), (x0, max(y0 - 3, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
        out_img = overlay_dir / f"c{cam}_{frame_idx:06d}.jpg"
        cv2.imwrite(str(out_img), img)
        print(f"  overlay: {out_img} ({len(boxes)} boxes)")


if __name__ == "__main__":
    main()
