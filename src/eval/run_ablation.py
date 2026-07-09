"""Ablation: spatio-temporal prior ON vs OFF, a tau sweep, and a scale test.

Four questions, each answered with its own evidence:

1. Is tau=0.5 a fair, fixed comparison point, or is either condition just
   luckier at that one threshold? -> sweep tau in [0.30, 0.85] step 0.05 for
   BOTH conditions FIRST (results/idf1_vs_tau.png, results/idf1_vs_tau.csv),
   record each condition's best tau, then use THAT best tau -- not a fixed
   default -- for the headline IDF1/switches numbers below. tau=0.5 is still
   reported alongside it as the "robust" (untuned) reference point, so the
   headline can't be read as silently cherry-picked.

2. At those two operating points (robust tau=0.5, and each condition's own
   best tau), does the prior actually help identity consistency? -> IDF1 /
   ID-switches / fragmentation with vs without the prior
   (results/ablation.csv, results/ablation_idf1_switches.png, built from the
   best-tau numbers).

3. Did the embedding quick-win (median pooling + padded crops, see
   src/prep/extract_embeddings.py) actually move IDF1? -> before/after table
   at the fixed tau=0.5 robust point (old mean-pool/no-pad tracklets vs new
   median-pool/padded tracklets), plus the new embeddings' own best-tau
   number, via --compare-tracklets (skipped with a note if that file isn't
   present -- this script still runs standalone).

4. Does gating actually save comparisons? Raw counts on this dataset (38
   tracklets, 6 identities) are NOT a fair demonstration either way -- with
   only 6 real identities in the gallery, "all pairs" and "gated" are
   nearly the same cost, and in fact our --no-prior run collapses to 1
   gallery entry almost immediately, so it does FEWER comparisons than the
   gated run at this toy scale. That's a scale artifact, not the point.
   The actual claim ("gating matters at 50-200 cameras", per CLAUDE.md's
   wider system) is about how comparisons/query scales with total
   accumulated gallery size N: ungated cost is O(N) (compare every query
   against the whole gallery); gated cost is bounded by how many identities
   were plausibly active within the topology Δt window, independent of N.
   We can't measure N=5000 from a 6-person clip, so this is an explicit,
   labeled SYNTHETIC model, anchored to this dataset's own measured
   tracklet arrival rate and topology.json's max_gap, not an empirical
   result (results/comparisons_vs_scale.png).
"""
import argparse
import csv
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from src.engine.associate import associate  # noqa: E402
from src.eval.metrics import compute_metrics  # noqa: E402


def run_condition(tracklets, topology, tau, min_half_width, max_gap, use_prior):
    predictions, n_global_ids = associate(tracklets, topology, tau, min_half_width, max_gap, use_prior,
                                           verbose=False)
    summary = compute_metrics(predictions, tracklets, name="prior" if use_prior else "no_prior")
    total_comparisons = sum(p["n_candidates"] for p in predictions)
    return {
        "n_global_ids": n_global_ids,
        "idf1": float(summary["idf1"].iloc[0]),
        "num_switches": int(summary["num_switches"].iloc[0]),
        "num_fragmentations": int(summary["num_fragmentations"].iloc[0]),
        "total_comparisons": total_comparisons,
        "mean_candidates_per_tracklet": total_comparisons / len(predictions),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracklets", default="tracklets/tracklets.json")
    ap.add_argument("--topology", default="tracklets/topology.json")
    ap.add_argument("--tau", type=float, default=0.5,
                     help="robust (untuned) reference tau, reported alongside each condition's best tau")
    ap.add_argument("--min-half-width", type=float, default=2.0)
    ap.add_argument("--max-gap", type=float, default=None)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--compare-tracklets", default="tracklets/tracklets_meanpool_nopad.json",
                     help="older-style tracklets.json (e.g. mean-pool, no padding) to diff the "
                          "embedding quick-win against at tau=0.5; skipped if missing")
    args = ap.parse_args()

    with open(args.tracklets) as f:
        tracklets = json.load(f)
    with open(args.topology) as f:
        topology = json.load(f)
    max_gap = args.max_gap if args.max_gap is not None else topology.get("max_gap", 10.0)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    colors = ["#4C72B0", "#DD8452"]

    # --- 1. tau sweep FIRST (drives the headline's best-tau, not a fixed guess) ---
    taus = np.round(np.arange(0.30, 0.85 + 1e-9, 0.05), 2)
    sweep_results = {True: [], False: []}
    print(f"=== tau sweep [{taus[0]:.2f}..{taus[-1]:.2f} step 0.05] ===")
    for use_prior in (True, False):
        for tau in taus:
            r = run_condition(tracklets, topology, float(tau), args.min_half_width, max_gap, use_prior)
            sweep_results[use_prior].append(r)
            print(f"  {'prior' if use_prior else 'no_prior':<9} tau={tau:.2f}  IDF1={r['idf1']:.3f}  "
                  f"n_ids={r['n_global_ids']:3d}  switches={r['num_switches']:3d}")

    sweep_idf1 = {up: [r["idf1"] for r in sweep_results[up]] for up in (True, False)}
    best_i = {up: int(np.argmax(sweep_idf1[up])) for up in (True, False)}
    best_tau = {up: float(taus[best_i[up]]) for up in (True, False)}
    best_result = {up: sweep_results[up][best_i[up]] for up in (True, False)}
    print(f"\nbest IDF1 with prior:    {best_result[True]['idf1']:.3f} at tau={best_tau[True]:.2f}")
    print(f"best IDF1 without prior: {best_result[False]['idf1']:.3f} at tau={best_tau[False]:.2f}")

    # --- 2. headline: robust tau=0.5 AND each condition's own best tau ---
    print(f"\n=== with-prior vs no-prior: robust tau={args.tau} vs best-tau ===")
    robust = {up: run_condition(tracklets, topology, args.tau, args.min_half_width, max_gap, up)
              for up in (True, False)}
    label_of = {True: "with_prior", False: "no_prior"}

    print(f"{'condition':<12}{'tau':>7}{'n_ids':>7}{'IDF1':>8}{'switches':>10}{'fragment':>10}{'cand/trk':>10}")
    for use_prior in (True, False):
        label = label_of[use_prior]
        r5 = robust[use_prior]
        print(f"{label:<12}{args.tau:7.2f}{r5['n_global_ids']:7d}{r5['idf1']:8.3f}{r5['num_switches']:10d}"
              f"{r5['num_fragmentations']:10d}{r5['mean_candidates_per_tracklet']:10.2f}")
        rb = best_result[use_prior]
        print(f"{label + ' (best)':<12}{best_tau[use_prior]:7.2f}{rb['n_global_ids']:7d}{rb['idf1']:8.3f}"
              f"{rb['num_switches']:10d}{rb['num_fragmentations']:10d}{rb['mean_candidates_per_tracklet']:10.2f}")

    # headline plot/csv use each condition's own best-tau result
    headline = {label_of[up]: best_result[up] for up in (True, False)}

    with open(out_dir / "ablation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "tau", "n_global_ids", "idf1", "num_switches", "num_fragmentations",
                    "total_comparisons", "mean_candidates_per_tracklet"])
        for use_prior in (True, False):
            label = label_of[use_prior]
            w.writerow([f"{label}_tau0.5", args.tau, robust[use_prior]["n_global_ids"], robust[use_prior]["idf1"],
                        robust[use_prior]["num_switches"], robust[use_prior]["num_fragmentations"],
                        robust[use_prior]["total_comparisons"], robust[use_prior]["mean_candidates_per_tracklet"]])
            w.writerow([f"{label}_besttau", best_tau[use_prior], headline[label]["n_global_ids"],
                        headline[label]["idf1"], headline[label]["num_switches"],
                        headline[label]["num_fragmentations"], headline[label]["total_comparisons"],
                        headline[label]["mean_candidates_per_tracklet"]])
    print(f"wrote {out_dir / 'ablation.csv'}")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    labels = list(headline.keys())
    axes[0].bar(labels, [headline[l]["idf1"] for l in labels], color=colors)
    axes[0].set_ylabel("IDF1")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("IDF1 (each condition's best tau)")
    axes[1].bar(labels, [headline[l]["num_switches"] for l in labels], color=colors)
    axes[1].set_ylabel("ID switches")
    axes[1].set_title("ID switches (best tau)")
    fig.tight_layout()
    fig.savefig(out_dir / "ablation_idf1_switches.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out_dir / 'ablation_idf1_switches.png'}")

    # --- 3. embedding quick-win before/after (median pool + padded crops) ---
    compare_path = pathlib.Path(args.compare_tracklets)
    if compare_path.exists():
        with open(compare_path) as f:
            old_tracklets = json.load(f)
        print(f"\n=== embedding quick-win before/after (tau={args.tau} unless noted) ===")
        print(f"{'condition':<12}{'old mean/no-pad':>18}{'new median/pad':>18}{'new @best-tau':>16}")
        with open(out_dir / "embedding_quickwin_before_after.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["condition", "old_meanpool_nopad_tau0.5_idf1", "new_medianpool_pad_tau0.5_idf1",
                        "new_medianpool_pad_besttau_idf1", "best_tau"])
            for use_prior in (True, False):
                label = label_of[use_prior]
                old_r = run_condition(old_tracklets, topology, args.tau, args.min_half_width, max_gap, use_prior)
                new_r5 = robust[use_prior]
                new_best = best_result[use_prior]
                print(f"{label:<12}{old_r['idf1']:18.3f}{new_r5['idf1']:18.3f}"
                      f"{new_best['idf1']:11.3f} (tau={best_tau[use_prior]:.2f})")
                w.writerow([label, old_r["idf1"], new_r5["idf1"], new_best["idf1"], best_tau[use_prior]])
        print(f"wrote {out_dir / 'embedding_quickwin_before_after.csv'}")
    else:
        print(f"\n[note] --compare-tracklets {compare_path} not found; skipping embedding before/after "
              f"table. Generate it with:\n"
              f"  python -m src.prep.extract_embeddings --pool mean --pad 0 --out {compare_path}")

    # --- 4. tau sweep plot/csv ---
    with open(out_dir / "idf1_vs_tau.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tau", "idf1_with_prior", "idf1_no_prior"])
        for tau, wp, np_ in zip(taus, sweep_idf1[True], sweep_idf1[False]):
            w.writerow([tau, wp, np_])

    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.plot(taus, sweep_idf1[True], "o-", label="with prior", color=colors[0])
    ax2.plot(taus, sweep_idf1[False], "o-", label="no prior", color=colors[1])
    ax2.set_xlabel("tau (cosine similarity threshold)")
    ax2.set_ylabel("IDF1")
    ax2.set_title("IDF1 vs tau")
    ax2.set_ylim(0, 1)
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(out_dir / "idf1_vs_tau.png", dpi=150)
    plt.close(fig2)
    print(f"wrote {out_dir / 'idf1_vs_tau.png'}")

    # --- 5. synthetic gallery-scale test ---
    print("\n=== synthetic gallery-scale test (comparisons/query) ===")
    duration_s = max(t["t_end"] for t in tracklets) - min(t["t_start"] for t in tracklets)
    arrival_rate = len(tracklets) / duration_s  # tracklets/sec, measured from THIS dataset
    gated_const = arrival_rate * max_gap
    N_values = [50, 100, 200, 500, 1000, 2000, 5000]
    ungated = N_values
    gated = [min(n, gated_const) for n in N_values]
    print(f"(SYNTHETIC, not measured: modeled from this dataset's arrival rate "
          f"{arrival_rate:.3f} tracklets/s over {duration_s:.0f}s and topology.json's max_gap={max_gap}s "
          f"-> gated comparisons/query saturate at ~{gated_const:.1f}, independent of gallery size N, "
          f"while ungated grows linearly with N)")
    print(f"{'N':>6}{'ungated':>12}{'gated':>12}")
    for n, u, g in zip(N_values, ungated, gated):
        print(f"{n:6d}{u:12d}{g:12.1f}")

    with open(out_dir / "comparisons_vs_scale.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N_gallery_identities", "comparisons_per_query_ungated", "comparisons_per_query_gated"])
        for n, u, g in zip(N_values, ungated, gated):
            w.writerow([n, u, g])
    print(f"wrote {out_dir / 'comparisons_vs_scale.csv'}")

    fig3, ax3 = plt.subplots(figsize=(6, 4))
    ax3.plot(N_values, ungated, "o-", label="ungated (all-pairs)", color=colors[1])
    ax3.plot(N_values, gated, "o-", label="gated (topology-limited)", color=colors[0])
    ax3.set_xlabel("N gallery identities")
    ax3.set_ylabel("comparisons per query")
    ax3.set_title("Comparisons/query vs gallery scale (synthetic model)")
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig(out_dir / "comparisons_vs_scale.png", dpi=150)
    plt.close(fig3)
    print(f"wrote {out_dir / 'comparisons_vs_scale.png'}")


if __name__ == "__main__":
    main()
