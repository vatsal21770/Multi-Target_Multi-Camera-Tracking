"""Ablation: spatio-temporal prior ON vs OFF, a tau sweep, and a scale test.

Three separate questions, each answered with its own evidence:

1. At the paper's default tau, does the prior actually help identity
   consistency? -> IDF1 / ID-switches / fragmentation with vs without the
   prior (results/ablation.csv, results/ablation_idf1_switches.png).

2. Is that a fair comparison, or is tau just tuned to favor one condition?
   -> sweep tau in [0.30, 0.85] step 0.05 for BOTH conditions and plot IDF1
   vs tau (results/idf1_vs_tau.png), reporting each condition's best tau.

3. Does gating actually save comparisons? Raw counts on this dataset (38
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
    ap.add_argument("--tau", type=float, default=0.5, help="default tau for the headline with/without comparison")
    ap.add_argument("--min-half-width", type=float, default=2.0)
    ap.add_argument("--max-gap", type=float, default=None)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    with open(args.tracklets) as f:
        tracklets = json.load(f)
    with open(args.topology) as f:
        topology = json.load(f)
    max_gap = args.max_gap if args.max_gap is not None else topology.get("max_gap", 10.0)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. headline with-prior vs no-prior, at the default tau ---
    print(f"=== with-prior vs no-prior (tau={args.tau}) ===")
    headline = {}
    for use_prior in (True, False):
        label = "with_prior" if use_prior else "no_prior"
        headline[label] = run_condition(tracklets, topology, args.tau, args.min_half_width, max_gap, use_prior)

    print(f"{'condition':<12}{'n_ids':>7}{'IDF1':>8}{'switches':>10}{'fragment':>10}{'cand/trk':>10}")
    for label, r in headline.items():
        print(f"{label:<12}{r['n_global_ids']:7d}{r['idf1']:8.3f}{r['num_switches']:10d}"
              f"{r['num_fragmentations']:10d}{r['mean_candidates_per_tracklet']:10.2f}")

    with open(out_dir / "ablation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "tau", "n_global_ids", "idf1", "num_switches", "num_fragmentations",
                    "total_comparisons", "mean_candidates_per_tracklet"])
        for label, r in headline.items():
            w.writerow([label, args.tau, r["n_global_ids"], r["idf1"], r["num_switches"],
                        r["num_fragmentations"], r["total_comparisons"], r["mean_candidates_per_tracklet"]])
    print(f"wrote {out_dir / 'ablation.csv'}")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    labels = list(headline.keys())
    colors = ["#4C72B0", "#DD8452"]
    axes[0].bar(labels, [headline[l]["idf1"] for l in labels], color=colors)
    axes[0].set_ylabel("IDF1")
    axes[0].set_ylim(0, 1)
    axes[0].set_title(f"IDF1 (tau={args.tau})")
    axes[1].bar(labels, [headline[l]["num_switches"] for l in labels], color=colors)
    axes[1].set_ylabel("ID switches")
    axes[1].set_title("ID switches")
    fig.tight_layout()
    fig.savefig(out_dir / "ablation_idf1_switches.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out_dir / 'ablation_idf1_switches.png'}")

    # --- 2. tau sweep ---
    taus = np.round(np.arange(0.30, 0.85 + 1e-9, 0.05), 2)
    sweep_idf1 = {True: [], False: []}
    print(f"\n=== tau sweep [{taus[0]:.2f}..{taus[-1]:.2f} step 0.05] ===")
    for use_prior in (True, False):
        for tau in taus:
            r = run_condition(tracklets, topology, float(tau), args.min_half_width, max_gap, use_prior)
            sweep_idf1[use_prior].append(r["idf1"])
            print(f"  {'prior' if use_prior else 'no_prior':<9} tau={tau:.2f}  IDF1={r['idf1']:.3f}  "
                  f"n_ids={r['n_global_ids']:3d}  switches={r['num_switches']:3d}")

    best_prior_i = int(np.argmax(sweep_idf1[True]))
    best_noprior_i = int(np.argmax(sweep_idf1[False]))
    print(f"\nbest IDF1 with prior:    {sweep_idf1[True][best_prior_i]:.3f} at tau={taus[best_prior_i]:.2f}")
    print(f"best IDF1 without prior: {sweep_idf1[False][best_noprior_i]:.3f} at tau={taus[best_noprior_i]:.2f}")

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

    # --- 3. synthetic gallery-scale test ---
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
