"""Evaluate associate.py's predictions against GT identities via motmetrics.

associate.py's atomic unit of decision is the TRACKLET, not the video frame:
each tracklet already carries exactly one true identity (global_id_gt, set
from GT when the tracklet was built) and gets exactly one predicted identity
(predicted_global_id). There's no per-frame detection ambiguity left to
resolve -- a tracklet is GT-pure for its whole duration -- so we feed
motmetrics one accumulator "frame" per tracklet, processed in t_start order,
instead of expanding back to real video frames (that would add per-frame
IoU-matching machinery without adding evaluative signal, since ground truth
and hypothesis are already perfectly aligned per tracklet).

Consequences of this choice, so the numbers aren't misread:
  - IDF1 measures whether the SAME global_id_gt consistently maps to the
    SAME predicted_global_id across ALL of that person's tracklets --
    including across cameras, which is exactly what this project measures.
  - num_switches fires whenever a person's predicted id changes between one
    of their tracklets and the next (in time) -- a real identity error,
    cross-camera or within one camera.
  - num_fragmentations is structurally ~0 here: associate.py never leaves a
    tracklet unassigned, so a GT identity is never "lost" mid-track in this
    accumulator's terms. Association errors in this pipeline show up as ID
    switches, not fragmentations -- reported as such, not hidden.
"""
import argparse
import json

import motmetrics as mm

METRICS = ["idf1", "num_switches", "num_fragmentations", "num_matches", "num_objects"]


def build_rows(predictions, tracklets):
    gt_by_key = {(t["camera_id"], t["local_track_id"]): t["global_id_gt"] for t in tracklets}
    rows = [{"t_start": p["t_start"],
              "gt_id": gt_by_key[(p["camera_id"], p["local_track_id"])],
              "hyp_id": p["predicted_global_id"]} for p in predictions]
    rows.sort(key=lambda r: r["t_start"])
    return rows


def compute_metrics(predictions, tracklets, name="predictions"):
    rows = build_rows(predictions, tracklets)
    acc = mm.MOTAccumulator(auto_id=True)
    for r in rows:
        acc.update([r["gt_id"]], [r["hyp_id"]], [[0.0]])
    mh = mm.metrics.create()
    return mh.compute(acc, metrics=METRICS, name=name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", default="results/predictions.json")
    ap.add_argument("--tracklets", default="tracklets/tracklets.json")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    with open(args.predictions) as f:
        pred_data = json.load(f)
    with open(args.tracklets) as f:
        tracklets = json.load(f)

    name = args.name or args.predictions
    summary = compute_metrics(pred_data["predictions"], tracklets, name=name)
    mh = mm.metrics.create()
    print(mm.io.render_summary(summary, formatters=mh.formatters,
                                namemap=mm.io.motchallenge_metric_names))


if __name__ == "__main__":
    main()
