"""Cross-camera association: assign tracklets to global ids or mint new ones.

Processes tracklets/tracklets.json in t_start order, maintaining a gallery of
{global_id: {emb, last_cam, last_time, last_zone}}. For each tracklet:
  1. GATE candidate global_ids using the topology.json Δt window for
     (last_cam -> this_cam), unless --no-prior (then all gallery ids compare).
  2. Score gated candidates by cosine similarity vs the gallery embedding.
  3. Assign the best-scoring candidate if its score > --tau, else mint a new
     global_id.
  4. Update the assigned id's gallery entry (running-mean embedding,
     last_cam/last_time/last_zone).

global_id_gt is never read here -- it's GT-only, for eval/metrics.py.

Gate window construction (see task spec): take topology's own per-pair
[lo, hi] window, but
  - if the pair has fewer than 3 GT-derived samples, distrust the learned
    mean entirely and fall back to a permissive symmetric [-max_gap, +max_gap]
    (max_gap read from topology.json, matching derive_topology.py's own cutoff),
  - floor the window's half-width at --min-half-width (default 2s) so a
    tight/zero-std window from a handful of samples doesn't reject valid
    matches,
  - finally widen (never narrow) the window to also cover dt=0, since these
    cameras overlap and a near-simultaneous appearance in two cameras must
    always be able to pass the gate regardless of what the learned mean says.

Δt itself also needs to be boundary-aware, not just end-to-start. Many
tracklets (esp. cams 0/1, which see the whole room) span nearly the whole
~118s clip, so a plain new.t_start - gallery.last_end reads as e.g. -113s
for two cameras that actually picked up the same person one second apart --
and gets gated out even by a widened-to-include-0 window (this dataset's
tracklet durations are long enough that a naive "any interval overlap counts
as dt=0" fix over-corrects the other way: virtually every tracklet overlaps
virtually every other in a 2-minute clip with 6 people, collapsing everything
into one id). What actually distinguishes the two real cases is which
boundary of the gallery entry's last tracklet the new one lines up with:
  - simultaneous multi-camera entry: new.t_start falls inside
    [gallery.last_start, gallery.last_end] -> dt = new.t_start - last_start
    (how far apart the two cameras picked up the same entrance event)
  - sequential handoff after the identity actually disappeared: new.t_start
    is after last_end -> dt = new.t_start - last_end (the real gap)
"""
import argparse
import json
import pathlib

import numpy as np


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def gate_window(topology, cam_a, cam_b, min_half_width, max_gap):
    pair = topology["pairs"].get(f"{cam_a}->{cam_b}")
    if pair is None or pair["count"] < 3:
        lo, hi = -max_gap, max_gap
    else:
        lo, hi = pair["window"]
        center = (lo + hi) / 2.0
        half = max((hi - lo) / 2.0, min_half_width)
        lo, hi = center - half, center + half
    lo, hi = min(lo, 0.0), max(hi, 0.0)  # near-simultaneous co-occurrence must always pass
    return lo, hi


def delta_t(new_start, last_start, last_end):
    if last_start <= new_start <= last_end:
        return new_start - last_start  # simultaneous multi-camera entry
    return new_start - last_end  # sequential handoff (may be small/negative near the boundary)


def associate(tracklets, topology, tau, min_half_width, max_gap, use_prior, verbose=True):
    gallery = {}  # global_id -> {"emb", "n", "last_cam", "last_start", "last_time", "last_zone"}
    next_id = 0
    predictions = []

    for tr in sorted(tracklets, key=lambda t: t["t_start"]):
        cam = tr["camera_id"]
        emb = np.asarray(tr["embedding"], dtype=np.float32)

        if use_prior:
            candidate_ids = []
            for g, info in gallery.items():
                dt = delta_t(tr["t_start"], info["last_start"], info["last_time"])
                lo, hi = gate_window(topology, info["last_cam"], cam, min_half_width, max_gap)
                if lo <= dt <= hi:
                    candidate_ids.append(g)
        else:
            candidate_ids = list(gallery.keys())

        best_id, best_score = None, -1.0
        for g in candidate_ids:
            score = cosine(emb, gallery[g]["emb"])
            if score > best_score:
                best_id, best_score = g, score

        if best_id is not None and best_score > tau:
            assigned_id, is_new = best_id, False
        else:
            assigned_id, is_new = next_id, True
            next_id += 1

        if assigned_id in gallery:
            g = gallery[assigned_id]
            n = g["n"] + 1
            new_emb = (g["emb"] * g["n"] + emb) / n
            new_emb = new_emb / (np.linalg.norm(new_emb) + 1e-9)
            gallery[assigned_id] = {"emb": new_emb, "n": n, "last_cam": cam,
                                     "last_start": tr["t_start"], "last_time": tr["t_end"],
                                     "last_zone": tr["exit_zone"]}
        else:
            gallery[assigned_id] = {"emb": emb, "n": 1, "last_cam": cam,
                                     "last_start": tr["t_start"], "last_time": tr["t_end"],
                                     "last_zone": tr["exit_zone"]}

        if verbose:
            print(f"  cam={cam} track={tr['local_track_id']:>2} t=[{tr['t_start']:6.1f},{tr['t_end']:6.1f}]  "
                  f"n_candidates={len(candidate_ids):2d}  best_score={best_score:+.3f}  "
                  f"-> global_id={assigned_id}{'  (new)' if is_new else ''}")

        predictions.append({
            "camera_id": cam,
            "local_track_id": tr["local_track_id"],
            "t_start": tr["t_start"],
            "t_end": tr["t_end"],
            "predicted_global_id": assigned_id,
            "n_candidates": len(candidate_ids),
            "best_score": round(best_score, 4) if best_id is not None else None,
            "minted_new": is_new,
        })

    return predictions, next_id


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracklets", default="tracklets/tracklets.json")
    ap.add_argument("--topology", default="tracklets/topology.json")
    ap.add_argument("--out", default="results/predictions.json")
    ap.add_argument("--tau", type=float, default=0.5,
                     help="cosine similarity threshold to match vs mint a new global id")
    ap.add_argument("--min-half-width", type=float, default=2.0,
                     help="floor (seconds) on the gate window half-width at association time")
    ap.add_argument("--max-gap", type=float, default=None,
                     help="permissive fallback window +/- seconds for pairs with <3 GT samples; "
                          "defaults to topology.json's own max_gap")
    ap.add_argument("--no-prior", action="store_true",
                     help="disable topology/dt gating; compare against ALL gallery ids (ablation)")
    args = ap.parse_args()

    with open(args.tracklets) as f:
        tracklets = json.load(f)
    with open(args.topology) as f:
        topology = json.load(f)
    max_gap = args.max_gap if args.max_gap is not None else topology.get("max_gap", 10.0)
    use_prior = not args.no_prior

    print(f"associating {len(tracklets)} tracklets  "
          f"(prior={'ON' if use_prior else 'OFF (--no-prior)'}, tau={args.tau}, "
          f"min_half_width={args.min_half_width}s, max_gap={max_gap}s)")

    predictions, n_global_ids = associate(
        tracklets, topology, args.tau, args.min_half_width, max_gap, use_prior)

    total_comparisons = sum(p["n_candidates"] for p in predictions)
    n_minted = sum(1 for p in predictions if p["minted_new"])
    print(f"\n{len(tracklets)} tracklets -> {n_global_ids} global ids "
          f"({n_minted} minted, {len(tracklets) - n_minted} matched)")
    print(f"candidate comparisons: total={total_comparisons}  "
          f"mean/tracklet={total_comparisons / len(tracklets):.2f}")

    out = {
        "prior_used": use_prior,
        "tau": args.tau,
        "min_half_width_s": args.min_half_width,
        "max_gap_s": max_gap,
        "n_tracklets": len(tracklets),
        "n_global_ids": n_global_ids,
        "n_minted": n_minted,
        "total_candidate_comparisons": total_comparisons,
        "mean_candidates_per_tracklet": total_comparisons / len(tracklets),
        "predictions": predictions,
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {len(predictions)} predictions -> {out_path}")


if __name__ == "__main__":
    main()
