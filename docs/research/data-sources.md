# Data catalog: pro tennis data RogerNet can actually use

> Researched 2026-11-30 for **personal, non-commercial use**. Counts marked ✅ were
> checked directly against the GitHub / Hugging Face APIs. Others come from dataset
> pages or papers. Downloaded data goes in `data/` (git-ignored). Never commit it.

---

## Tier 1: download today, directly useful

### 1. Hawk-Eye 3D ball keypoints: AO + Roland Garros ⭐ best for the PINN
- **Repo:** [ryurko/hawkeye](https://github.com/ryurko/hawkeye) (fork: [seracio/hawkeye](https://github.com/seracio/hawkeye)). Scraped from the slams' CourtVision feeds.
- ✅ **805 pro matches**, ATP + WTA: Australian Open 2020–21 (503) and Roland Garros 2019–21 (302). ~287 MB of CSV, about 3k rows per match.
- `ball_trajectory/*.csv`, ✅ verified header:
  ```
  point_ID,set_num,game_num,point_num,serve_num,strike_index,position,x,y,z
  1_1_1_1,1,1,1,1,1,hit,-11.275,-0.895,2.952     # serve contact, 2.95 m high
  1_1_1_1,1,1,1,1,1,net,0.0,0.645,1.129          # crosses net at 1.13 m
  1_1_1_1,1,1,1,1,1,bounce,4.999,1.503,0.033     # lands in service box
  ```
  Metres, origin at centre of the net, x along the court (baselines ≈ ±11.9), z up.
  Points per shot: `hit`, `peak`, `net`, `bounce`. **Real Hawk-Eye 3D**, but sparse (not every frame).
- `play_by_play/*_pbp.csv`: serve speed, spin rpm, rally length, point outcome, error type, score state.
- **Use for:** fitting drag/Magnus/bounce constants on real pro shots (PINN), next-shot
  location forecasting (sequence of hit → bounce positions per rally), validating the simulator.
- **Licence:** none stated; the data is scraped. Fine for personal use, don't redistribute.
- Get it:
  ```bash
  git clone --depth 1 https://github.com/ryurko/hawkeye.git data/hawkeye
  ```

### 2. RacketVision: broadcast video + ball + racket labels
- **HF:** [linfeng302/RacketVision](https://huggingface.co/datasets/linfeng302/RacketVision) · code: [OrcustD/RacketVision](https://github.com/OrcustD/RacketVision) · paper: [arXiv 2511.17045](https://arxiv.org/abs/2511.17045) (AAAI 2026)
- ✅ **431 tennis rally videos** (1080p MP4, from pro broadcasts on YouTube per the paper). Tennis folder ~2 GB, whole repo 7.5 GB.
- Per-frame ball `Frame,X,Y,Visibility` CSV + 5-keypoint racket labels (COCO JSON) + trajectory PKLs. Frames must be extracted locally.
- **Licence:** MIT. Not gated.
- **Use for:** training/validating the 2D ball detector, ball-trajectory forecasting (the paper benchmarks this).
- Get it:
  ```bash
  .venv/bin/hf download linfeng302/RacketVision --repo-type dataset --include "tennis/*" --local-dir data/racketvision
  ```

### 3. Match Charting Project: symbolic shot sequences
- [JeffSackmann/tennis_MatchChartingProject](https://github.com/JeffSackmann/tennis_MatchChartingProject): 5,000+ pro matches, every shot coded (type, direction, depth, outcome). CC BY-NC-SA 4.0.
- **Use for:** "predict the next shot" transformer (Phase 1), no video needed.

### 4. TrackNet ball dataset
- Kaggle mirror: [sofuskonglevoll/tracknet-tennis](https://www.kaggle.com/datasets/sofuskonglevoll/tracknet-tennis) (TrackNet paper data, ~19k broadcast frames, ball + hit labels; contents not verified, since the Kaggle page needs a login/JS).
- **Use for:** extra ball-detector training data.

---

## Tier 2: useful, with some friction

| Dataset | What | Access |
|---|---|---|
| [F3Set](https://github.com/F3Set/F3Set) (ICLR 2025) | 11,584 clips from 114 pro broadcast matches (e.g. US Open 2021); every shot's contact frame + fine-grained shot type + bounces. Data README at [F3EST/F3Tennis](https://github.com/F3EST/F3Tennis/tree/main/data) | GitHub. Check that README for video access |
| [OSL-loc-tennis-public](https://huggingface.co/datasets/OpenSportsLab/OSL-loc-tennis-public) | 3,445 clips, 33,791 events: serve / swing / bounce × near / far court, ms timestamps | HF, gated (accept terms), AGPL-3.0 |
| [CalTennis](https://huggingface.co/datasets/demalenk/caltennis) | 51 h, 11M frames, 40 players, **2–6 synced calibrated cameras @ 60 Hz**: real multi-view for 3D pose. Not pro and not broadcast | HF, CC BY-NC 4.0, **120 GB** |
| [Kaggle tenis_backview](https://www.kaggle.com/datasets/gastonarielfrancois/tenis-backview) | 10 videos, per-frame player position, ball centre, 4 court points | Kaggle login (contents unverified) |
| [Kaggle AO 2019 final](https://www.kaggle.com/datasets/robseidl/tennis-atp-tour-australian-open-final-2019) | Djokovic–Nadal: every hit with stroke type + player/opponent positions | Kaggle login (contents unverified) |
| [TennisVL / TennisExpert](https://arxiv.org/abs/2603.13397) | 202 Grand Slam matches (472 h, 2019–25), 40k rallies with shot sequences + commentary. YouTube links + annotations only | Release location not found yet |
| [Pose2Trajectory](https://arxiv.org/abs/2411.04501) | Vienna Open footage with joints + ball, "available for research" | Ask the authors |
| [Multi-view tennis ball (IEEE DataPort)](https://ieee-dataport.org/documents/multi-view-tennis-ball-dataset-trajectory-estimation-drone-and-court-cameras-annotated) | Drone + court cameras, per-frame ground-truth ball coords, Magnus error analysis. 2.9 GB, CC BY 4.0 | Paid DataPort subscription |

## Tier 3: watch / future
- **OpenHawk dataset** ([HF](https://huggingface.co/datasets/dothings/openhawk)): ~2,000 broadcast matches of 3D ball flights + 3D skeletons at 60 Hz. **Empty on 2026-11-30.** When it lands, it's the single best dataset for Phase 4.
- `N-il/tennis-3d-synthetic`, `mandipgoswami/racket-sports-impact-synth` on HF: synthetic. Unverified, but possibly useful for pretraining.
- 56 datasets are tagged `tennis` on HF ([list](https://huggingface.co/datasets?other=tennis)); most of the rest are match results / betting odds (tabular).

---

## Raw footage you can watch (to run the tracking pipeline on)

| Source | What's there | Notes |
|---|---|---|
| **Tennis TV** ([tennistv.com](https://www.tennistv.com/library/tournament-highlights), YouTube channel) | Free daily highlights and extended highlights; full replays, condensed replays and an archive back to 1990 for subscribers | Broadcast angle (high behind baseline), the angle every tracker above is trained on |
| **ATP site** ([atptour.com video](https://www.atptour.com/en/video/extended-highlights-brilliant-baez-battles-past-tabilo-for-santiago-2024-title)) | Free "Extended Highlights" per match, including Challenger finals | Same broadcast angle |
| **ATP Challenger TV** | Many Challenger matches streamed; Tennis Channel partnership since 2025 | Lower-tier pro, often a **single fixed camera**, which is easier to track |
| **College tennis: PlaySight / Track.Tennis** ([PlaySight live](https://playsight.com/articles/smartscore-technology-changing-the-game-in-college-tennis/)) | ITA streaming partners; fixed court cameras at most D1 programs; free with an account; some re-airs | **Fixed, elevated, static camera = ideal for homography + ball tracking**. Players are high level (many go pro) |
| **ESPN+ NCAA Championships** ([on-demand](https://www.espn.com/watch/collections/9ab630eb-d001-4742-b1dd-8ffd5789c9e3/on-demand/_/device/android)) | D1 singles/doubles championship matches, court-level feeds | Subscription |
| **ITF World Tennis Tour Live** ([itftennis.com](https://itftennis.com/en/world-tennis-tour-live)) | Streams of ITF pro-circuit events | Fixed cameras |

All of this footage is copyrighted. Keep it local, use it for personal research only, and
follow each platform's terms on downloading.

---

## Recommended data plan

1. **Now:** clone **Hawk-Eye** (805 matches of real 3D pro ball data). Fit the
   drag + Magnus + bounce PINN on it, then train a next-bounce-location transformer.
2. **Next:** pull **RacketVision tennis** (431 rallies) to train/benchmark the 2D ball
   tracker on the Mac. Add TrackNet frames for more variety.
3. **Then:** run that tracker + YOLO-pose + court homography over college/Challenger
   fixed-camera footage and Tennis TV highlights to build your own ball + skeleton sequences.
4. **Watch** for the OpenHawk release, which would replace step 3 for broadcast matches.
