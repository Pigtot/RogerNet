# Research notes: tennis motion forecasting with transformers + PINNs

> Background research for RogerNet's first project (researched 2026-11-30).
> Goal: predict what happens next in a tennis rally (ball path, player joints,
> next shot) using transformers, with physics-informed losses for the ball.
> Hardware: Apple M5 Max, 128 GB unified memory, PyTorch `mps` backend.

---

## 1. Bottom line

1. **The data is the hard part, not the model.** No open dataset gives pro-match
   video with ball, pose and court labels together. Broadcast footage is
   copyrighted, so keep raw video local and never commit it (`data/` is git-ignored).
2. **Turn video into trajectories once, then train on the trajectories.**
   The pipeline is: 2D ball detector → court keypoints → homography → player pose → physics fit.
   After that, the transformer trains on small numeric sequences, which suits the Mac.
3. **Start with simulated data.** A differentiable drag + Magnus + bounce simulator
   produces unlimited labelled rallies, has no licensing issues, and gives
   you the PINN from day one. Move to real footage after that works.
4. **Hybrid > pure PINN.** The strongest pattern in recent work: a network
   predicts *initial conditions* (velocity, spin) and a differentiable ODE
   integrates the flight. Physics guarantees plausible paths; the network
   handles what physics can't (where the player decides to hit).

---

## 2. Data sources

> **Full, verified catalog: [data-sources.md](data-sources.md).** Headline: [ryurko/hawkeye](https://github.com/ryurko/hawkeye)
> has real Hawk-Eye 3D ball keypoints (hit / peak / net / bounce, metres) for **805 AO + RG
> pro matches**, and RacketVision has **431 broadcast tennis rallies** with per-frame ball labels (MIT).

| Source | What it gives | Licence / caveats |
|---|---|---|
| [Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject) | Shot-by-shot *symbolic* data (shot type, direction, depth, outcome), 5,000+ pro matches | CC BY-NC-SA 4.0. No coordinates, but the easiest way to start "next shot" prediction |
| [OpenHawk](https://github.com/maxsegan/openhawk) | Full pipeline: broadcast video → 3D ball flights (metres, court frame, 60 Hz) + 3D 17-joint player skeletons | Code PolyForm Noncommercial; data CC BY-NC 4.0. **Detectors require CUDA** (MPS not mentioned). Announced ~2,000-match dataset; [HF page](https://huggingface.co/datasets/dothings/openhawk) was **empty** on 2026-11-30, so check again |
| [RacketVision](https://arxiv.org/abs/2511.17045) (2025) | Ball tracking + racket keypoints, 942 pro broadcasts from YouTube (431 tennis games) | Research benchmark; check access terms |
| [TrackNet](https://arxiv.org/abs/1907.03698) dataset | Ball labels on broadcast frames (V1 ~19k frames, V2 ~78k) | Ball only; from the authors' project page |
| [TrackNetV4](https://arxiv.org/abs/2409.14543) | 23k+ frames, includes multi-ball scenes | Ball only |
| [Roboflow tennis-court-keypoints](https://universe.roboflow.com/tracker-project/tennis-court-keypoints-16vae) | Court keypoint labels | CC BY 4.0 |

**Footage:** "open-source professional match video" basically doesn't exist.
Practical options are YouTube highlights/full matches downloaded for personal
research (stay local, don't redistribute), or filming your own club matches
(you own those; a fixed elevated phone camera makes tracking much easier).

---

## 3. Perception stack (video → numbers)

| Stage | Proven option | Notes for Mac |
|---|---|---|
| Ball 2D | TrackNetV2/V4 (heatmap over 3 stacked frames) | Small CNN, trains/infers fine on `mps` |
| Court | Keypoint CNN (ResNet) → homography to court metres | See the PyTorch keypoint notebook in [tennis_analysis](https://github.com/bfb/tennis_analysis) (copy of abdullahtarek's project) |
| Players | YOLO-pose (17 COCO joints) or ViTPose | Ultralytics is AGPL-3.0. Some transformer ops may need `PYTORCH_ENABLE_MPS_FALLBACK=1` |
| Events | Hit / bounce detection (velocity sign changes, or a small 1D-CNN) | Bounces + hits split the rally into individual flights |
| 3D lift | Physics fit per flight (minimise reprojection error) | This is where the PINN plugs in |

Reference end-to-end projects: [OpenHawk](https://github.com/maxsegan/openhawk),
[Tennis-AI-Tracker](https://github.com/Paulyang5049/Tennis-AI-Tracker) (AGPL),
[Tennis-Vision](https://github.com/HarshTomar1234/Tennis-Vision), [TennisVision](https://github.com/ma74a/TennisVision).

---

## 4. Physics of the ball (for the PINN)

Flight ODE, with v = velocity, ω = spin (rad/s), m = 0.057 kg, r ≈ 0.0325 m,
A = πr², ρ = 1.205 kg/m³:

```
m dv/dt = m g                                   # gravity, g = (0, 0, -9.81)
        - ½ ρ A C_d |v| v                       # quadratic drag
        + ½ ρ A C_L |v|² (ω̂ × v̂)               # Magnus lift (topspin dips, slice floats)
C_d ≈ 0.50–0.55 (roughly constant over playing speeds)
C_L ≈ 0.6 · S,   S = r|ω| / |v|  (spin ratio)
dω/dt ≈ -0.025 ω                                 # slow spin decay
```

Values from the OpenHawk physics notes (citing Rod Cross) and the
[Tennis Warehouse aerodynamics summary](https://twu.tennis-warehouse.com/learning_center/aerodynamics2.php):
wind-tunnel C_d ≈ 0.507 (Goodwill et al.), trajectory-fit C_d 0.49–0.52 and
C_L 0.1–0.3 (Cross & Lindsey). Measurements vary by method, so **treat C_d and
C_L as learnable parameters and initialise them from these values**.

Bounce (OpenHawk fit to Hawk-Eye impacts): vertical restitution ≈ 0.89 (hard)
/ 0.92 (clay) at 16° incidence, falling ~0.007 per degree; horizontal speed
retained ≈ 0.6–0.7. Heading preserved.

Known difficulty: **spin is weakly observable** from a single camera. It often
hits its bounds in fits, so regularise it.

### Relevant PINN / physics-learning work
- [PINN + monocular vision for table tennis](https://www.sciencedirect.com/science/article/pii/S0923596526001104): infers 3D path and drag/Magnus from one camera. Closest template.
- [Chiha et al., PINN for 3D projectile motion](https://mires.prd.fr/wp-content/uploads/sites/684/2024/06/PINNS_Chiha.pdf): recovers unobservable parameters such as drag.
- [SynthNet](https://pure.itu.dk/en/publications/synthnet-leveraging-synthetic-data-for-3d-trajectory-estimation-f/) (MM '24): lawn tennis, 3D from monocular video, trained **only on physics-simulated data**.
- [Where Is The Ball](https://arxiv.org/html/2506.05763v1) (2025): adds projection consistency on top of SynthNet.
- [TT3D](https://arxiv.org/pdf/2504.10035) (CVPRW 2025), [Uplifting Table Tennis](https://arxiv.org/html/2511.20250): drag + Magnus 3D reconstruction and spin estimation.

---

## 5. Forecasting models (the transformer part)

- [Pose2Trajectory](https://arxiv.org/abs/2411.04501) (AlShami, Boult, Kalita): **the closest prior work.**
  Faster R-CNN players → TrackNet ball → ViTPose joints → encoder-decoder
  Transformer predicts the player's future trajectory. Finds that body joints
  are essential for prediction.
- [Shot-intention Transformer on Match Charting data](https://www.aemjournal.org/index.php/AEM/article/view/3582):
  a 6-layer encoder over shot sequences, multi-task (shot type / direction).
- [Transformer ball-state predictor for a table-tennis robot](https://arxiv.org/pdf/2606.11464): sim-to-real for ball forecasting.

### Suggested RogerNet architecture
```
per-timestep token = [ball xyz, ball vel] + [near player 17×3 joints] + [far player 17×3 joints]
        │  linear embed + time embedding + "who is hitting" embedding
        ▼
causal Transformer encoder (≈ 6–12 layers, d=256–512; fits easily in 128 GB)
        │
        ├── head A: next player joint positions (regression, MSE/L1)
        ├── head B: next shot type / target zone (classification, MCP-style labels)
        └── head C: ball initial conditions (v0, ω) after the next contact
                     ──► differentiable drag+Magnus+bounce integrator ──► ball path
loss = data loss + λ · physics residual (‖m·a − F_gravity − F_drag − F_Magnus‖²)
```

---

## 6. Hardware notes (M5 Max, 128 GB)

- Unified memory → large batches and long sequences for trajectory transformers. This is the Mac's strength.
- Video perception (detectors on millions of frames) is the slow part. Apple
  Silicon training is generally slower than NVIDIA ([Apple forum report](https://discussions.apple.com/thread/256057418),
  [arXiv 2501.14925](https://www.arxiv.org/pdf/2501.14925)). Process video once and cache trajectories to disk.
- OpenHawk's detectors require CUDA. Running them unchanged needs a cloud GPU, or a port to `mps`.
- Not every op is implemented on MPS. Set `PYTORCH_ENABLE_MPS_FALLBACK=1` when a model complains.
- For YOLO on Apple Silicon, see [Roboflow's M4 benchmarks](https://blog.roboflow.com/putting-the-new-m4-macs-to-the-test/). No published ViTPose/RTMPose MPS numbers were found, so benchmark them yourself.

---

## 7. Proposed roadmap

| Phase | Build | Data | Runs on Mac? |
|---|---|---|---|
| **0. Physics sandbox** | Differentiable PyTorch simulator (gravity + drag + Magnus + bounce); PINN that recovers C_d, C_L, spin from noisy simulated points | Synthetic | Yes, fast |
| **1. Symbolic next-shot model** | Small Transformer on Match Charting shot sequences → predict next shot type/direction | MCP (CSV) | Yes, fast |
| **2. 2D tracking pipeline** | TrackNet ball + court keypoints/homography + YOLO-pose players → per-frame JSON | Local video, TrackNet/Roboflow labels | Yes, slow |
| **3. 3D lift** | Fit Phase 0 physics to 2D tracks by reprojection loss → 3D ball flights in court metres | Output of phase 2 | Yes |
| **4. Multimodal forecaster** | Transformer over ball + both skeletons, physics-constrained ball head | Phases 2–3 (or OpenHawk data if released) | Yes |

Phases 0 and 1 are independent and give quick wins. Phase 4 is the ambitious goal.

---

## 8. Open questions / to verify
- Whether the OpenHawk dataset on Hugging Face gets populated (empty on 2026-11-30).
- RacketVision download access and licence.
- MPS speed of TrackNet / YOLO-pose at broadcast resolution on the M5 Max (benchmark it).
- Licence choice for RogerNet itself. Most useful data here is **non-commercial only**.
