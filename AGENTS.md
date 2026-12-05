# AGENTS.md — guide for AI agents (and humans) working on RogerNet

## What this is
RogerNet is a PyTorch machine-learning project developed on an Apple Silicon Mac.
Remote: `https://github.com/Pigtot/RogerNet.git` (branch `main`). SSH users can use `git@github.com:Pigtot/RogerNet.git`.

## Start here
1. `docs/project-brief.txt`: the user's full brief (rules on causality, figures, honesty). It wins over everything else.
2. `docs/PLAN.md`: milestones M0–M4, code layout, dataset verdicts, interdisciplinary ideas.
3. Figures are static PNG/PDF only (no HTML/dashboards). Explain things at a high-school level.
   Model documentation uses black-and-white, single-column scientific figures with readable labels.
   Plot training curves from the logs and trained examples from saved predictions and their scoring labels.
   Demo recordings replay the running code on simulated inputs.

The [README](README.md) maps the working experiments. For commands, results and limits, see
[ball forecasting](docs/forecast-experiments.md) and [player motion and replay](docs/motion-and-replay.md).

For the short-horizon network comparison, see the [benchmark and scored windows](docs/benchmarks/).
The [figures](docs/figures/) include the numbers needed to redraw them. The [demos](docs/demos/) include playback and recording commands.

## Current project direction
Tennis motion forecasting: transformers that predict ball paths, player joints and the
next shot, plus a physics-informed (drag + Magnus + bounce) ball model.
Read `docs/research/tennis-forecasting.md` first: it covers datasets, physics constants,
prior work and the phased roadmap. `docs/research/data-sources.md` lists every usable
dataset with download commands; the project is personal / non-commercial use only.

## Environment
- Python 3.12 (Homebrew: `/opt/homebrew/bin/python3.12`) in a local `.venv/`.
- Always run Python through the venv: `.venv/bin/python ...` (or `source .venv/bin/activate`).
- Dependencies are pinned:
  - `requirements.txt` — runtime (torch, numpy, pandas, scikit-learn, tensorboard, ...).
  - `requirements-dev.txt` — dev tools (jupyterlab, ipykernel, pytest, ruff); includes runtime.
  - If you add a package, pin it in the right file with a `#` comment saying what it's for.
- GPU = Apple `mps` backend. Never hard-code `"cuda"`; use `rogernet.get_device()` / `TrainConfig.device`.
- Accelerators (measured, see docs/benchmark.md): PyTorch MPS and MLX run on the GPU (MLX ~2–3× faster for
  training); the Neural Engine is reachable only via Core ML for fp16 INFERENCE. GRUs are ~2× slower on MPS.
  Never call `.cpu()`/`float()` on GPU tensors every step — buffer and copy (see training/train.py).
- Two backends: `train.backend: mlx` (default, fastest) or `torch` (reference). Keep them identical:
  any model change must be made in BOTH transformer.py/rnn.py and mlx_models.py, and
  tests/test_mlx_backend.py (weight copy → same outputs) must pass.
- MLX precision: the package sets MLX_ENABLE_TF32=0 (full float32) in rogernet/__init__.py. On M5 the
  TF32 default gives ~1e-3 relative matmul error — never enable it for PINN/derivative work.
- Don't train PyTorch-MPS and MLX in the same process at the same time: they compete for the GPU.
- Jupyter kernel: "Python (RogerNet)" points at this `.venv`.
- Homebrew tools available: `python@3.12`, `ffmpeg` (video probe/decode), `deno` (yt-dlp's JS runtime),
  `gh`, `git-lfs`, `wget`, `tree`, `cmake`, `libomp`.
- The package is installed editable (`pip install -e .`), so `python -m rogernet <cmd>` works.

Recreate the environment from scratch:
```bash
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pip install -e .
.venv/bin/python -m ipykernel install --user --name rogernet --display-name "Python (RogerNet)"
.venv/bin/python -m rogernet smoke
```

Experiments (one command each; outputs in runs/<experiment>/<time>_seed<N>/, `latest` symlink):
```bash
.venv/bin/python -m rogernet run configs/m1_smoke.yaml              # 40 s end-to-end check (not results)
.venv/bin/python -m rogernet run configs/m1_synthetic.yaml --seed 0  # Phase 1 (~6 min on M5 Max, CPU)
.venv/bin/python -m rogernet plot runs/m1_synthetic/latest           # redraw figures from saved CSV/logs
.venv/bin/python -m rogernet guide                                   # docs/guide/tennis-forecast-lab.pdf
.venv/bin/python -m rogernet run configs/m1_synthetic.yaml --backend torch --device mps  # PyTorch reference
.venv/bin/python -m rogernet run configs/m1_synthetic.yaml --backend mlx   # MLX (config default)
.venv/bin/python -m rogernet accel                                   # CPU vs MPS vs MLX vs Core ML/Neural Engine
```
A run folder holds: config.yaml, environment.json, splits.json, normalizer.json, metrics.json,
training_summary.json, data/*.csv|npz (numbers behind every figure), logs/, checkpoints/, teaching/, figures/.

Data workflow (always plan → fetch → probe → audit → report):
```bash
.venv/bin/python -m rogernet acquire plan racketvision-tennis --limit-videos 8   # exact files + bytes, no download
.venv/bin/python -m rogernet acquire fetch racketvision-tennis                    # pinned revision, budget-checked
.venv/bin/python -m rogernet acquire fetch caltennis | hawkeye-courtvision | tennis-mocap
.venv/bin/python -m rogernet acquire youtube <url> --permission creative-commons  # refuses non-CC videos
.venv/bin/python -m rogernet acquire local ~/Movies/match.mov --note "my club match"
.venv/bin/python -m rogernet probe && .venv/bin/python -m rogernet audit
.venv/bin/python -m rogernet contact-sheet && .venv/bin/python -m rogernet report
.venv/bin/python -m rogernet env && .venv/bin/python -m rogernet bench --device mps
```

Common commands:
```bash
.venv/bin/pytest                 # run tests
.venv/bin/ruff check . && .venv/bin/ruff format .   # lint + format
.venv/bin/jupyter lab            # notebooks
.venv/bin/tensorboard --logdir runs   # training curves
```

## Layout
```
configs/
  default.yaml       # seed, device, paths, 5 GB download budget, retries
  sources.yaml       # SOURCE MANIFEST: url, licence, rights note, units, fps, provenance per field
src/rogernet/        # importable package — all reusable code lives here
  cli.py             # `python -m rogernet <command>` (acquire/probe/audit/contact-sheet/report/env/smoke/bench)
  config.py          # project root + YAML loading
  device.py          # get_device(): mps > cuda > cpu
  envrecord.py       # exact environment record -> docs/environment.json
  bench.py           # smoke training + timed MPS/CPU benchmark
  acquisition/       # hf.py, git_source.py, youtube.py, http.py, local.py, selectors.py,
                     # budget.py, inventory.py (SHA-256 per file), report.py (probe/audit/report)
  video/             # probe.py (ffprobe: fps, PTS, VFR, decode errors, scene cuts), frames.py
  plotting/          # style.py (house figure style), contact_sheet.py, m1_figures.py, guide.py (PDF guide)
  physics/           # constants.py (BallParams + sources), flight.py (gravity, drag, Magnus), integrate.py (RK4)
  data/              # synthetic.py (simulator + noisy sensor), splits.py (by trajectory), windows.py (causal)
  models/            # baselines.py, features.py (train-only normalisation), rnn.py (GRU), transformer.py,
                     # mlx_models.py (SAME models in MLX + load_from_torch for equivalence tests)
  training/train.py  # masked loss, AdamW, per-step loss + gradient logs, validation-only checkpointing
  training/train_mlx.py  # MLX twin of train.py: same logs/checkpoint rules, compiled step, async GPU work
  evaluation/        # distance errors, group bootstrap intervals and paired network comparisons
  teaching/two_knob.py  # physics-informed REGRESSION (speed, Cd): loss surface + identifiability
  motion/            # player transformer: Tennis-MoCap BVH reader (bvh.py, mocap.py), people-held-out
                     # windows, frame-/joint-token transformers (MLX + PyTorch twins), GRU, baselines,
                     # evaluation and figures (`python -m rogernet motion train`); export_coreml.py
                     # ships the hip-frame model to the Mac app (macos/RogerNet: Body Forecast window)
  experiments/m1_synthetic.py  # Phase 1 end-to-end runner
  accel.py           # accelerator benchmark: PyTorch CPU/MPS, MLX GPU, Core ML (incl. Neural Engine compute plan)
scripts/live_preview.swift # native macOS viewer for the training PNG
tests/               # pytest: real behaviour (generated videos, permission gate, atomic writes, smoke)
docs/                # brief, PLAN, research, acquisition-report.md, environment.json, benchmark.md
data/                # git-ignored: raw/<source>/ downloads, inventory/ (inventory, plans, probes, audit)
outputs/             # git-ignored: generated figures (may contain broadcast frames — never share)
```

## Conventions
- Start every file with a `#` header comment saying what the file is for.
- Use `#` section comments (`# --- Section ---`) to split long files into readable parts.
- Comment the *why*, not just the *what*, especially for tensor shapes: `# (batch, channels, H, W)`.
- Keep model code in `src/rogernet/models/`, data code in `src/rogernet/data/`, entry points in `scripts/`.
- Don't commit `.venv/`, datasets, checkpoints (`*.pt`, `*.pth`), or `.env` files (see `.gitignore`).
- Never commit or share frames from broadcast footage (`outputs/` is git-ignored for this reason).
- Every downloaded file must go through `rogernet.acquisition` so it lands in the inventory with its revision + hash.
- YouTube: only Creative-Commons or own uploads; never cookies/logins/paywall or DRM bypass.
  Candidates + rejected sources (Tennis TV = Standard Licence → not downloadable) live in configs/youtube_candidates.yaml.
