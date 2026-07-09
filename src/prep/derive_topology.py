"""Learn per-camera-pair Δt priors + zone transitions from GT-associated tracklets.

For every person (global_id_gt) and every ORDERED pair of their distinct
tracklets (A, B) with B.t_start > A.t_start, this is a candidate observed
transition "camera_id(A) -> camera_id(B)" with dt = B.t_start - A.t_end,
kept only if abs(dt) <= --max-gap.

That cutoff matters on this dataset: cams 0/1 see the whole room and each
produce ONE tracklet spanning nearly the full ~118s clip per person, while
cams 2/3 fragment into several short tracklets nested inside that span.
Naively taking "the next tracklet by t_start" in a merged per-person
timeline pairs cam1's [17,118] tracklet against an unrelated cam2 fragment
starting at t=49, giving dt ~= -70s -- a sort artifact, not a transition.
Gating on a plausible max gap (this is a small room; a real handoff between
overlapping cameras is near-instant) discards those and keeps every
genuine near-zero / small-gap pairing, including multiple simultaneous
ones when a person enters two other cameras' views around the same time.

Self-pairs (A and B in the same camera) happen when a person's track breaks
and re-acquires within one camera -- kept deliberately, so associate.py can
gate re-acquisition the same way it gates a cross-camera handoff.

This lab setup has overlapping FOVs, so cross-camera dt clusters near/below 0
(person visible in B before leaving A's view) -- not filtered out, since a
negative dt is exactly the overlap signal we want the prior to allow.

Window per pair: [mean - k*std, mean + k*std], with the half-width floored at
--min-half-width so a pair with 0-1 samples (std undefined or 0) doesn't
collapse to a window so tight it rejects a near-simultaneous / near-zero-dt
transition. Not clamped to >=0 -- that would break the overlap case above.

This only fits summary statistics (thresholds), no model training, matching
CLAUDE.md's "algorithm, not weights" constraint. global_id_gt is GT-only and
used here to learn the prior; associate.py itself never reads it.
"""
import argparse
import itertools
import json
import pathlib
from collections import defaultdict

import numpy as np


def load_tracklets(path):
    with open(path) as f:
        return json.load(f)


def collect_transitions(tracklets, max_gap):
    by_person = defaultdict(list)
    for tr in tracklets:
        by_person[tr["global_id_gt"]].append(tr)

    pair_dts = defaultdict(list)
    pair_zone_counts = defaultdict(lambda: defaultdict(int))
    for person_id, trs in by_person.items():
        trs_sorted = sorted(trs, key=lambda t: t["t_start"])
        for i, a in enumerate(trs_sorted):
            for b in trs_sorted[i + 1:]:
                if b["t_start"] <= a["t_start"]:
                    continue
                dt = b["t_start"] - a["t_end"]
                if abs(dt) > max_gap:
                    continue
                pair = (a["camera_id"], b["camera_id"])
                pair_dts[pair].append(dt)
                zone_key = f"{a['exit_zone']}->{b['entry_zone']}"
                pair_zone_counts[pair][zone_key] += 1
    return pair_dts, pair_zone_counts


def fit_window(dts, k, min_half_width):
    n = len(dts)
    if n == 0:
        mean, std = 0.0, None
    elif n == 1:
        mean, std = dts[0], 0.0
    else:
        mean, std = float(np.mean(dts)), float(np.std(dts, ddof=1))
    half_width = max(k * (std or 0.0), min_half_width)
    return {
        "count": n,
        "mean_dt": round(mean, 4),
        "std_dt": round(std, 4) if std is not None else None,
        "window": [round(mean - half_width, 4), round(mean + half_width, 4)],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracklets", default="tracklets/tracklets.json",
                     help="tracklets.json or tracklets_raw.json both work; "
                          "only camera_id/global_id_gt/t_start/t_end/entry_zone/exit_zone are used")
    ap.add_argument("--out", default="tracklets/topology.json")
    ap.add_argument("--k", type=float, default=3.0, help="std multiplier for window half-width")
    ap.add_argument("--min-half-width", type=float, default=0.2,
                     help="floor (seconds) on window half-width, guards against degenerate "
                          "windows from 0-1 samples")
    ap.add_argument("--max-gap", type=float, default=10.0,
                     help="max |dt| (seconds) for a tracklet pair to count as a transition "
                          "candidate; filters sort artifacts from long, whole-clip tracklets")
    args = ap.parse_args()

    tracklets = load_tracklets(args.tracklets)
    cameras = sorted({tr["camera_id"] for tr in tracklets})
    pair_dts, pair_zone_counts = collect_transitions(tracklets, args.max_gap)

    pairs_out = {}
    print(f"cameras: {cameras}  (fitting window = mean +/- max({args.k}*std, {args.min_half_width}s))")
    for a, b in itertools.product(cameras, cameras):
        dts = pair_dts.get((a, b), [])
        stats = fit_window(dts, args.k, args.min_half_width)
        stats["zone_transitions"] = dict(pair_zone_counts.get((a, b), {}))
        pairs_out[f"{a}->{b}"] = stats
        lo, hi = stats["window"]
        tag = "self" if a == b else "cross"
        print(f"  cam {a} -> cam {b} [{tag}]: n={stats['count']:3d}  "
              f"mean={stats['mean_dt']:+.3f}s  std={stats['std_dt']}  window=[{lo:+.3f}, {hi:+.3f}]s")

    out = {
        "cameras": cameras,
        "k_std": args.k,
        "min_half_width_s": args.min_half_width,
        "max_gap": args.max_gap,
        "pairs": pairs_out,
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {len(pairs_out)} ordered pairs -> {out_path}")


if __name__ == "__main__":
    main()
