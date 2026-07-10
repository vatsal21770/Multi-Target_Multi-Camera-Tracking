# Multi-Target Multi-Camera Tracking — Cross-Camera Association Engine

Live, network-wide person tracking across a camera network: assign every person a **globally
unique, stable identity** as they move between overlapping and non-overlapping cameras.

This repository contains **one hard sub-component built end-to-end** — the cross-camera
**association engine (Build Option A)** — plus the full system design for scaling to 200+ cameras.

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — the system design: tiering, association, topology,
  vector search, messaging, storage, capacity math, hardware plan, failure modes, privacy, ADRs.
- **This README** — what was built, how to run it, and measured results.

---

## Demo

The engine assigns a global ID to each person and holds it across all four cameras.
`results/overlay.mp4` shows the boxes + predicted global IDs on a 2×2 camera grid.

<!-- To embed the video on GitHub: open this README in the GitHub web editor, drag
     results/overlay.mp4 onto this line, and GitHub replaces it with a playable link.
     A lightweight alternative that always renders is a GIF preview: -->

![overlay preview](results/overlay_preview.gif)

> ▶️ Full video: [`results/overlay.mp4`](results/overlay.mp4)

---

## What it does

```mermaid
flowchart LR
  A["extract_frames"] --> B["make_tracklets<br/>(GT + homography)"]
  B --> C["extract_embeddings<br/>(OSNet ReID)"]
  C --> D["derive_topology<br/>(learned Δt priors)"]
  D --> E["associate<br/>(gate → cosine → assign)"]
  E --> F["evaluate<br/>(IDF1 · switches · scale)"]
  E --> G["render_overlay<br/>(visual)"]
```

Per-camera tracklets are fused into global identities using **appearance similarity gated by
spatio-temporal plausibility** (camera topology + learned transition-time priors). See
[ARCHITECTURE.md §3](ARCHITECTURE.md#3-cross-camera-association--global-id).

**Dataset:** EPFL *Multi-camera pedestrians*, Laboratory 6-people (4 calibrated cameras, 6
identities). See [DATA.md](DATA.md) for download URLs — the dataset is **not** committed.

---

## Results

| Condition | IDF1 @ τ=0.5 | IDF1 @ best τ | ID switches |
|---|---|---|---|
| **With spatio-temporal prior** | **0.553** | 0.789 | 13 |
| Appearance only | 0.211 | 0.947* | 0* |

\* appearance-only trivially collapses to one identity at low τ; wins only at strict τ on this
small clean clip. The prior's value is **robustness across τ** — see the full analysis in
[ARCHITECTURE.md §9](ARCHITECTURE.md#9-prototype-build-option-a--measured-results).

<p float="left">
  <img src="results/idf1_vs_tau.png" width="49%" />
  <img src="results/comparisons_vs_scale.png" width="49%" />
</p>

**On-device benchmark (NVIDIA Jetson AGX Orin, CUDA 8.7):**

| Device | Precision | ms/crop | crops/s | GPU mem |
|---|---|---|---|---|
| CPU (WSL) | fp32 | 143.98 | 6.9 | — |
| AGX Orin | fp32 | 3.73 | 268 | 397 MB |
| AGX Orin | fp16 | 3.29 | 304 | 235 MB |

---

## Clone and run

```bash
git clone https://github.com/vatsal21770/Multi-Target_Multi-Camera-Tracking.git
cd Multi-Target_Multi-Camera-Tracking

./scripts/setup.sh        # venv + deps; downloads dataset & weights if missing
./scripts/run.sh          # full pipeline, then opens the overlay (or --no-open on headless)
./scripts/benchmark.sh    # CPU/GPU embedding benchmark → results/benchmark_<device>.csv
```

`run.sh` options: `--record[=PATH]` also save the overlay video, `--no-open` skip the viewer
(headless / SSH), `--stride N` frame-sampling stride (default 25).

### Platform notes

- **Desktop / CPU:** a normal virtualenv; everything installs via pip.
- **NVIDIA Jetson:** the venv is **self-contained** (no `--system-site-packages`) to avoid the
  system pyOpenSSL/cryptography conflict that breaks pip. Provide the JetPack-matched
  `torch` and `torchvision` wheels in `./jetson_wheels/`; `setup.sh` installs from there and
  never pip-pulls a wrong-arch torch. Run in max-clock mode for representative numbers:
  ```bash
  sudo nvpmodel -m 0 && sudo jetson_clocks
  ```
- Device/precision are selected automatically (`src/utils/device.py`): CUDA if available, else
  CPU; fp16 on GPU, fp32 on CPU.

---

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -v
```
7 tests: GT parsing, grid→top-view geometry, homography round-trip, association gating
(same-ID inside the window, different-ID outside), and IDF1 sanity.
(The env var avoids a broken ROS pytest plugin on some machines.)

---

## Repository layout

```
src/
  prep/    extract_frames · make_tracklets_epfl · extract_embeddings · derive_topology
  engine/  associate            (gate → appearance → assign)
  eval/    metrics · run_ablation · visualize_ids · render_overlay
  utils/   device               (CPU / GPU / Jetson selection)
scripts/   setup.sh · run.sh · benchmark.sh
tests/     pytest suite
results/   plots, overlay video, metrics CSVs
ARCHITECTURE.md   full system design (the primary deliverable)
DATA.md           dataset download + layout
```

---

## Design notes & honesty

- **No model training** — OSNet ReID is used pretrained/zero-shot; the built component is an
  *algorithm* (gating + similarity + thresholds), not a trained model.
- **IDF1 ≈ 0.55** is modest and diagnosed: sub-100-px crops + zero-shot domain gap. A
  median-pool + padded-crop pass gave a *measured null result*, confirming the bottleneck is
  appearance ambiguity, not outlier noise. Production would fine-tune ReID on target cameras.
- The overlapping-FoV dataset yields weak transition priors; the engine's sparse-data
  floor/fallback compensates. Full limitations in
  [ARCHITECTURE.md §9](ARCHITECTURE.md#9-prototype-build-option-a--measured-results).