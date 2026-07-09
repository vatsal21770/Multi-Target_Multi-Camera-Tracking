"""Extract GT-labeled frames per camera from the EPFL 6p avis.

Reads data/gt/gt_lab_6p.txt (header is on line 2 -- line 1 is a lone
format-version "1"), samples one row every --stride rows, and pulls the
matching frame out of each camera's avi. Row index == real video frame
index for this GT file: the header's "step" field turned out to be fps
(25), not a row stride -- see inspection notes in CLAUDE.md history;
rows map 1:1 onto video frames (first_frame=0 confirms row 0 = frame 0).
"""
import argparse
import pathlib

import cv2


def parse_gt_header(gt_path):
    with open(gt_path) as f:
        lines = f.readlines()
    n_frames, n_people, grid_w, grid_h, step, first_frame, last_frame = (
        int(x) for x in lines[1].split()
    )
    return {
        "n_frames": n_frames,
        "n_people": n_people,
        "grid_w": grid_w,
        "grid_h": grid_h,
        "step": step,
        "first_frame": first_frame,
        "last_frame": last_frame,
    }


def extract_camera(video_path, frame_indices, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open {video_path}")
    n_written = 0
    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, img = cap.read()
        if not ok:
            print(f"  [warn] could not read frame {frame_idx} from {video_path.name}")
            continue
        out_path = out_dir / f"{frame_idx:06d}.jpg"
        cv2.imwrite(str(out_path), img)
        n_written += 1
    cap.release()
    return n_written


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gt", default="data/gt/gt_lab_6p.txt")
    ap.add_argument("--video-dir", default="data/video")
    ap.add_argument("--out-dir", default="data/frames")
    ap.add_argument("--cameras", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--stride", type=int, default=25,
                     help="sample every Nth GT row (row index == real frame index)")
    args = ap.parse_args()

    header = parse_gt_header(args.gt)
    frame_indices = list(range(0, header["n_frames"], args.stride))
    print(f"GT header: {header}")
    print(f"stride={args.stride} -> {len(frame_indices)} frames/camera "
          f"(frames {frame_indices[0]}..{frame_indices[-1]})")

    video_dir = pathlib.Path(args.video_dir)
    out_root = pathlib.Path(args.out_dir)
    for cam in args.cameras:
        video_path = video_dir / f"6p-c{cam}.avi"
        out_dir = out_root / f"c{cam}"
        n_written = extract_camera(video_path, frame_indices, out_dir)
        print(f"camera {cam}: {n_written}/{len(frame_indices)} frames -> {out_dir}")


if __name__ == "__main__":
    main()
