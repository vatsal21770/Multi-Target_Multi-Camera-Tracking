# MTMC Cross-Camera Association Engine

Cross-camera person association engine for the EPFL "Multi-camera pedestrians"
laboratory-6p dataset: per-camera tracklets in, globally consistent person IDs
out, evaluated with IDF1 / ID switches / fragmentation and an ablation of the
spatio-temporal prior. See `CLAUDE.md` for the full pipeline design and
`DATA.md` for dataset details.

## Clone and run

```bash
./scripts/setup.sh && ./scripts/run.sh
```

- `scripts/setup.sh` — one-time: creates `.venv`, installs dependencies,
  downloads the dataset into `data/` and the ReID weights into `weights/` if
  not already present, and prints a device report. Safe to re-run.
- `scripts/run.sh` — runs the full pipeline on-device (frame extraction ->
  tracklet building -> embeddings -> topology -> association -> ablation ->
  overlay rendering) and opens the resulting `results/overlay.mp4`. Useful
  flags: `--record[=PATH]` to also save a copy, `--no-open` for headless /
  SSH sessions (auto-detected when `$DISPLAY` isn't set), `--stride N` to
  change the frame-sampling stride (default 25).

Also available:

```bash
./scripts/benchmark.sh
```

Benchmarks `extract_embeddings.py` across the precisions available on the
current device (fp32 on CPU; fp32 and fp16 on CUDA) and writes
`results/benchmark_<device>.csv`.

All three scripts are POSIX bash, resolve their own repo root from the
script's location, and run unchanged on a CPU dev box or a Jetson (see the
Jetson note printed by `setup.sh` about JetPack-provided torch/torchvision/
opencv).
