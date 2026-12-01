# Tennis Forecast Lab: project plan

> Written 2026-11-30. Follows `docs/project-brief.txt` (brief v2, with the acquisition section; the brief always wins if they disagree).
> Machine: Apple M5 Max, 128 GB unified memory, Python 3.12, torch 2.15.0 (`mps` verified).
> Use: personal / non-commercial only.
> For work already running, see the [forecasting experiments](forecast-experiments.md) and [motion and replay guide](motion-and-replay.md). This plan also lists proposed experiments.
>
> Labels used in this plan: **[Published]** = a paper or dataset says so.
> **[Choice]** = my engineering decision. **[Hypothesis]** = an idea we will test, not a fact.

---

## 0. The question in one sentence

*If the computer has watched the first part of a rally, can it guess where the ball
(and later the players) will be 0.2 s and 0.5 s from now, and does knowing physics
help when the camera misses the ball?*

Vocabulary (first use):
- **Forecast**: a guess about the future made only from the past ("past" = the *prefix*).
- **Horizon**: how far ahead we guess (0.2 s, 0.5 s).
- **Baseline**: the simplest sensible guess, e.g. "the ball keeps its current speed". A fancy model must beat it.
- **Transformer**: a network that reads a sequence and lets each moment "look at" (attend to) every other past moment.
- **PINN (physics-informed neural network)**: a network whose loss also punishes it when its output breaks a physics equation.
- **Loss**: a "mistake score" that training tries to make smaller.

---

## 1. Dataset verdicts (checked 2026-11-30)

I checked each dataset in the brief and in your table at its source. Some claims in the table are **wrong** and are flagged.

| Dataset | What it really is | Verdict for us |
|---|---|---|
| **RacketVision** (HF `linfeng302/RacketVision`, MIT) | ✅ 431 pro broadcast tennis rallies, 1080p MP4, ball `Frame,X,Y,Visibility` + 5-pt racket labels; sparse manual labels + dense interpolated tracks | **Primary real-video source** (Phase 2). Audit which fields are manual and which are interpolated, and never feed `future_rkt` as input |
| **Fine-Tennis10** (HF `madou-ai/Fine-Tennis10`, CC BY-NC 4.0, auto-gated) | 16,153 stroke-centred clips, ~79 frames @ 50 fps, from **350 pro clay matches** (FFT, 2021–24); 2D + "lifted" 3D skeletons, meshes, **2D ball per frame**, 10 stroke labels; 2.99 GB | **Best pro ball + pose data that come from the same clips** → Phase 4 pose + stroke anticipation. The 3D is *estimated*. Check whether lifting/smoothing used future frames |
| **Fine-Tennis10-RGB** | 105–112 GB broadcast clips; form-gated, research only, no redistribution | Only if we need pixels. Skip for now |
| **Hawk-Eye scrape** (`ryurko/hawkeye`) | ✅ 805 AO 2020–21 + RG 2019–21 matches; real 3D ball positions (metres) at **hit / peak / net / bounce** only; **no timestamps**; no licence | Physics sanity checks on real pro shots, solved as a geometry-only path fit (no timestamps, so we can't fit timing). Not a frame-rate forecasting set |
| **Tennis-MoCap** (`jdpulgarin/Tennis-MoCap`, CC BY-SA 3.0) | Real Optitrack mocap @ 100 Hz, 17 league players, 6 strokes, BVH with 23 points | Early **joint-forecasting learning branch** (measured 3D truth). Not pro, and no ball data |
| **CalTennis** (HF `demalenk/caltennis`, CC BY-NC, 120 GB) | 51 h, 40 players, 2–6 synced calibrated cameras @ 60 Hz. ❌ **Your table says "3D mocap ground truth"; it does not have any.** The site says multi-view consistency is a "label-free proxy" | Later: multi-view 3D checks. Not mocap truth |
| **Vid2Player3D** (`nv-tlabs/vid2player3d`) | ❌ **Your table calls it the "core backbone"; it can't be.** README: trained models "currently not available due to license issues of the video footage". Needs Isaac Gym, Python 3.7/3.8, CUDA. No YouTube scripts or match list. The "3,345 clips / 28 matches" figure belongs to a *different* action-spotting dataset (Hong et al. 2022) | **Reference only**, not a dependency (the brief agrees) |
| **2024 US Open Serve** (`jasnwag/tennis_serve_dataset`, CC BY 4.0) | README: 5,966 serves, 109 players, 113 matches. 3D = RTMPose 2D → **MotionBERT-lifted** (estimated) → **DTW time-warped** to a template; data on Google Drive | Serve biomechanics (joint angles, speed labels). ⚠️ DTW and lifting use the whole clip, so **not causal**. Not for forecasting |
| **TrackNet** (Kaggle mirror) | ~19.8k broadcast frames, ball xy + visibility + hit/bounce flags | Ball-detector training/validation (only if we build a detector) |
| **THETIS** | ❌ Not 8,374 clips: that's the *file count* across 5 modalities. Really 1,980 Kinect RGB sequences + 1,217 skeletons, 55 indoor subjects, 12 strokes | Optional stroke-embedding pretraining. Big domain gap from broadcast |
| **Pose2Trajectory** (`alshami52/Pose2Trajectory`, MIT) | One CSV of both players' joints + ball (Vienna Open). Code in one file | Reference baseline for Phase 4 |
| **Match Charting Project** | 5k+ pro matches as shot codes (no coordinates) | Optional "shot language model" side branch |

The **source manifest** (`data/manifest.yaml`, committed) will record each one's URL, version, access date, licence, units, FPS, joint order, and whether each quantity is *measured / annotated / detected / interpolated / reconstructed*.

---

## 2. Interdisciplinary and novel ideas

These ideas come from other fields. Each is marked with its status and the phase where it
enters. None of them is assumed to help: each one is an ablation (an experiment that adds
or removes one thing to see whether it matters).

### From control theory and robotics
1. **Hybrid automaton physics** [Choice]. A ball's life is a chain of *modes*
   (flying → bounce → flying → racket hit). Each mode has smooth equations, and
   each switch is a *reset map* (an instant velocity change). This is how robotics
   models bouncing and walking. It gives us a principled way to never apply the
   smooth flight equation through an impact (the brief requires this). Phase 1 uses free flight, Phase 3 adds bounce.
2. **Kalman filter / Unscented Kalman filter baseline** [Choice]. Aerospace and radar
   trackers (and Hawk-Eye-style systems) combine a physics guess with noisy
   measurements, and they skip missing frames naturally. This is the **strongest honest
   baseline** for "noisy or missing detections", and most tennis ML papers skip it. Phase 1–2.
3. **Sim-to-real domain randomisation** [Published in robotics, Hypothesis here].
   Train on synthetic arcs with randomised drag, spin, noise and dropout so the model
   doesn't overfit one exact physics. Phase 1, tested in Phase 3.

### From applied maths (scientific ML)
4. **Universal differential equation** [Published concept: Rackauckas et al.]: known
   physics + a *small* neural network that learns only the leftover force. It sits between
   the brief's comparison #1 (no physics) and #2 (a fixed physics integrator). Phase 3 ablation.
5. **SINDy equation discovery** [Published: de Silva, Brunton et al. 2020 used falling
   balls]. Fit a sparse sum of candidate terms (v, |v|v, ω×v …) and see whether the
   computer *rediscovers* quadratic drag from data. The paper warns that drag can hide
   gravity. That is a good teaching moment, and a real check on Hawk-Eye arcs. Phase 3 side experiment.
6. **Identifiability analysis** [Choice, from system identification]. Before fitting
   drag + spin + launch speed from a short arc, plot the loss surface over two parameters.
   A long flat valley means "the data can't tell these apart". This *doubles* as the
   brief's required 3D loss-surface figure. Phase 1.

### From NLP / self-supervised learning
7. **Masked trajectory pretraining** [Published in basketball/soccer: UniTraj ICLR 2025,
   TranSPORTmer 2024; Hypothesis for tennis]. Hide random frames (like BERT hides words)
   and train the model to fill them in. Missing detections then become a skill the model
   has practised. This aims straight at the research question. Phase 2 ablation.

### From autonomous driving and statistics
8. **Multi-future (mixture) heads + best-of-K and likelihood** [Published practice in
   driving forecasting]. After a racket hit there are several plausible shots, so we
   predict K weighted futures and report **both** minADE@K and negative log-likelihood
   (the brief forbids best-of-K alone). Phase 4.
9. **Conformal prediction** [Published for trajectories, Hypothesis for tennis]. A cheap
   statistics method that turns any forecaster's errors on held-out data into a radius
   that covers the truth e.g. 90% of the time. It gives honest "uncertainty circles" in
   figures and keeps scenario spread separate from calibrated intervals. Phase 2–4.

### From sports science and cognitive psychology
10. **The "occlusion test", run on the model** [Novel framing; Published for humans:
    Farrow et al. 2005, Jalali et al. 2019]. Psychologists cut videos off at
    −0.3 s, −0.2 s … before racket contact and measure when *expert humans* beat chance
    at guessing shot direction. Experts mostly rely on the last ~0.3 s. We run the
    same protocol on our model: accuracy vs. cutoff-before-contact. Then we hide
    body parts (racket arm vs. legs), like their "stick-figure swap" studies. This is
    an input-removal test, which the brief prefers over attention maps. Phase 4 (needs Fine-Tennis10 contact labels).
11. **Kinetic-chain features** [Published biomechanics]. Power flows legs → hips →
    shoulder → elbow → wrist. Joint-angle velocity order may anticipate stroke type
    better than raw coordinates. Phase 4 ablation.

### From geometry and physics teaching
12. **Court symmetry** [Choice]. Mirroring left↔right and swapping ends (180° turn) gives
    free data augmentation and an *equivariance test*: does a mirrored rally get a
    mirrored forecast? Also a teaching figure: **drag breaks time-reversal symmetry**.
    Play a drag arc backwards and it gains energy, which is the brief's "drag's dissipative sign" check made visual.

---

## 3. Architecture (code layout) [Choice]

```
src/rogernet/
  cli.py              # `python -m rogernet <cmd>`: one entry point for everything
  config/             # YAML configs (seed, data, model, train); every run saves a copy
  data/
    manifest.py       # reads/validates data/manifest.yaml (provenance per field)
    synthetic.py      # 3D ball generator (free flight, then bounce), ground truth known
    racketvision.py   # adapter → cached tensors; keeps masks, visibility, provenance
    finetennis.py     # adapter (Phase 4)
    hawkeye.py        # adapter (physics sanity checks)
    windows.py        # CAUSAL windowing: prefix ≤ t0, targets > t0, with tests
    splits.py         # split by match/video/rally BEFORE windowing; saves split IDs
  physics/
    constants.py      # m, r, ρ, Cd, CL… with units + sources
    flight.py         # a(v, ω, wind) = g − k|u|u + a_Magnus
    integrate.py      # RK4 in torch (differentiable), float32 on MPS / float64 on CPU
    events.py         # bounce reset map, known impact times first
  models/
    baselines.py      # last position, constant velocity, Kalman/UKF, fitted ODE
    rnn.py            # GRU / LSTM
    transformer.py    # ≤4 layers, d=256, 4–8 heads, <10M params, masks + Δt embedding
    hybrid.py         # prefix → initial state → differentiable integrator (comparison #2)
    pinn.py           # conditional PINN f(c, t) → (r̂, v̂), tanh head (comparison #3)
  training/           # loop, losses (data / physics / IC logged separately), checkpoints
  evaluation/         # masked ADE/FDE per horizon, coverage counts, ablation tables
  plotting/           # one module per figure type; writes PNG + PDF + CSV + caption.md
  guide/              # builds the illustrated PDF guide from run outputs
runs/<date>_<name>/   # config, seed, split IDs, logs.csv, metrics.json, ckpt, figures/
tests/                # physics checks, causality leak test, gradient checks, MPS/CPU smoke
```

Defaults: float32, device auto (`mps` → `cpu`) or `--device`, no `.cuda()`, no CUDA-only packages.
Figures: matplotlib, coolwarm for signed values centred at 0, a sequential palette for magnitudes,
and a visible label on every figure: `REAL DATA` / `SYNTHETIC` / `CONCEPT` / `UNCALIBRATED`.

---

## 4. Milestones

Each milestone ends with: what works, measured results, 3–6 figures (each with a
question, axes, units and a 2–3 sentence caption), limitations, and the next command.

### M0: Foundations + real-video acquisition (brief v2)
- Status: **implemented**. See `docs/acquisition-report.md`, `docs/environment.json`, `docs/benchmark.md`.
- Source manifest `configs/sources.yaml`. The `rogernet.acquisition` CLI follows
  plan → fetch (pinned revision, 5 GB budget, retries, SHA-256) → probe (ffprobe PTS/VFR/decode) → audit → report.
- Sources in order: RacketVision tennis (all 431 clips) → CalTennis smallest complete session →
  YouTube **Creative-Commons only** via yt-dlp (ZooTennis junior/college/ITF clips) → local / direct-HTTP importers.
  Plus Hawk-Eye keypoints and Tennis-MoCap (git).
- The original teaching archive stays local in `docs/reference/teaching-v0/`. The [illustrated M1 guide](guide/tennis-forecast-lab.pdf) shows the project's own teaching experiment.
- Data manifest. Download sizes are confirmed **before** any download.
- Exact environment record (`pip freeze`, OS, chip), saved per run.
- **Mac benchmark**: warm-up, then 100 timed steps of a tiny transformer on `mps` vs `cpu`
  with `torch.mps.synchronize()`. Data loading is timed separately. Report examples/s and memory.
- Tests: analytic gravity-only arc (the computer must match the textbook formula), drag
  only ever removes energy, units/time consistency, and a causality test (changing future
  frames must not change the input window).
- ✅ Done when: `python -m rogernet smoke` passes on CPU and MPS.

### M1: Synthetic physics + first forecasts
- Status: **implemented** (`python -m rogernet run configs/m1_synthetic.yaml --seed 0`; guide in
  `docs/guide/tennis-forecast-lab.pdf`). Device: GPU (`mps`) at the user's request; see docs/benchmark.md for
  CPU vs MPS vs MLX vs Core ML/Neural Engine measurements. Result (synthetic): fitted physics beats both networks.
- 3D generator: gravity + quadratic drag (wind = 0, spin = 0), then documented Magnus.
  Split whole trajectories **before** windowing. Add noise + random dropout.
- Baselines: last position, constant velocity, Kalman filter, fitted ODE (same noisy prefix).
- Tiny GRU and tiny transformer, horizons 0.2 s and 0.5 s.
- **Teaching fit**: 2-parameter (launch speed, Cd) physics-informed regression. Produces the
  3D loss surface + contour + optimiser path (figure 4), which is also the identifiability lesson (idea 6).
- Figures: 1 (timeline/overlay), 2 (court + 3D view), 3 (train/val curves), 4, 5 (gradient norms + per-layer heatmap), 6 (signed error heatmap), 8 (baselines by horizon).
- ✅ Done when: `python -m rogernet run configs/m1_synthetic.yaml --seed 0` reproduces everything.

### M2: Real broadcast video (RacketVision)
- First experiment: `.venv/bin/python -m rogernet run configs/m2_racketvision.yaml --live`.
  It compares last position, constant velocity, a GRU, and a transformer using sparse human ball
  annotations. The model sees the past one second in image pixels, with each annotation's time
  and visibility. Predictions are made at 0.2 and 0.5 seconds. Scores use nearby visible manual
  labels within 60 ms and retain their actual time and coverage.
- The loader checks the pinned inventory and presentation timestamps, excludes windows that
  span detected camera cuts, and groups by the supplied match IDs. Those IDs have not been
  matched independently to complete original broadcasts.
- On this Mac, the two MLX runs took about 17 seconds each. The transformer averaged 83–86
  pixels of error near 0.2 s across the two runs, versus 129 pixels for constant velocity.
  At 0.5 s the GRU and transformer both averaged about 140–142 pixels. Each run scored
  1,662 of 2,941 eligible test windows at 0.2 s and 2,010 at 0.5 s. Open the
  `heldout_forecasts` figures under `runs/m2_racketvision/latest/figures/`.
- Run the racket comparison with `--racket-ablation`. It uses visible, exact-frame manual
  racket labels from the observed portion of each clip. The compared models have matching
  input width, initial weights, training windows, and scoring labels. Intervals on the paired
  error differences resample supplied match IDs.
- The simple racket inputs gave no clear improvement on held-out clips in two MLX runs
  (about 28–29 seconds each). On all scored windows, adding racket inputs changed GRU mean
  error by −1.6 to +0.9 pixels across the two horizons and runs. Transformer mean error rose by
  2.7 to 6.0 pixels. All paired 95% intervals included zero, including those for windows with
  visible racket keypoints. The figures and paired scores are in
  `runs/m2_racketvision_racket/latest/`.
- Run `--cross-attention` to add a transformer that lets each observed ball frame weigh
  visible racket observations across the prefix. Matching it against its own zero-racket
  control measures the contribution of the extra observations in that architecture. The
  comparison with concatenation also changes the model capacity. Both comparisons use the
  same windows and labeled targets as the first trials. The design follows the attention idea
  in the [RacketVision paper](https://arxiv.org/html/2511.17045v3) and uses RogerNet's sparse
  labels and time-based forecast horizons.
- In two cross-attention runs (42–43 seconds each), mean error near 0.5 s was 139–140
  pixels, 6.0–9.9 pixels below concatenation. Both paired 95% intervals were below zero.
  Against the cross-attention model's own ball-only control, the mean gains across both
  horizons were 0.3–2.0 pixels and every interval on all scored windows included zero.
  The cross-attention transformer has 13,700 parameters and the concatenation model has
  9,412. The two runs reuse the same test clips. See `runs/m2_racketvision_fusion/latest/`.
- Masked-pretraining ablation (idea 7). Conformal radius (idea 9).
- Metrics: masked ADE/FDE in pixels and normalised units, label coverage per horizon,
  manual-label vs pseudo-label scores reported separately.
- ✅ Done when: held-out comparison table + an annotated forecast figure on real clips exist.

### M3: The three physics comparisons (synthetic 3D)
- Implemented so far: the [synthetic diagnostics experiment](forecast-experiments.md#m3--what-changes-when-a-network-learns-the-flight-equation) compares a conditional PINN with its physics penalty on and off, a fitted physics model, and recurrent and transformer baselines. The trainable starting-state estimator below remains a planned comparison.
- (1) learned, no physics; (2) hybrid state estimator + differentiable RK4; (3) **true conditional PINN**
  with ODE residuals dr̂/dt − v̂ and dv̂/dt − a(v̂), with context c held fixed and normalisation chain rule documented.
- Run the full PINN backward + optimiser step on MPS first, with a CPU float64 gradient check.
- Universal-DE ablation (idea 4), SINDy side experiment (idea 5), Hawk-Eye geometry-only sanity fit.
- Then bounce: piecewise segments + reset map at known impact times. Net collisions are out of scope in v1.
- Figures: 7 (physics residual, impacts excluded), 8 (ablation: none / hybrid / PINN).
- ✅ Done when: we can say *when physics helps and when it hurts*, with numbers.

### M4: Players, strokes, multiple futures
- The [motion and replay guide](motion-and-replay.md) covers the existing simulated rally forecasters, illustrated swings and single-camera pose estimates. The real-data joint and stroke experiments below are planned.
- Joint forecasting: Tennis-MoCap (held-out *people*), then Fine-Tennis10 skeleton + ball from the **same clips**.
- Stroke anticipation only with trustworthy contact labels → confusion matrix (figure 9), occlusion-test curve (idea 10).
- Mixture-of-futures head (idea 8) → scenario figure (11). Attention heatmap (10) labelled honestly, plus input-removal tests.

### Deliverable all the way through: the illustrated guide
`python -m rogernet guide` → `docs/guide/tennis-forecast-lab.pdf`. Each milestone adds a chapter
in plain language, built from **real run outputs only**. Every page is rendered and checked
for cropped or overlapping text. Concept toy figures are labelled `CONCEPT`.

---

## 5. Rules that protect honesty (from the brief, enforced in code)
- Inputs must exist at or before t0, including preprocessing. There's a unit test for leaks.
- Split by match/video/person/trajectory **before** making windows. Test data is never used to choose settings.
- Missing ≠ (0, 0): keep a visibility mask and confidence.
- 2D image coordinates for real video. Homography only for grounded points. No metric 3D claims without trusted truth.
- No smooth flight residual through impacts. No energy conservation with drag.
- Never fabricate plots. If a simple baseline wins, the report says so.

---

## 6. What I need from you (only these)
1. **OK to download** (I check exact sizes before downloading): Hawk-Eye repo ~287 MB · RacketVision tennis ~2 GB ·
   Tennis-MoCap (small, size checked first) · Fine-Tennis10 2.99 GB (M4, later).
2. **Fine-Tennis10 gate (M4 only)**: you log in to Hugging Face yourself (`.venv/bin/hf auth login`)
   and click "agree" on the dataset page. I can't enter credentials for you.
