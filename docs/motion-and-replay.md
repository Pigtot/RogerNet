# Players, rackets and rally replay

For a forehand, RogerNet can show how an illustrated player swings, forecast where two simulated players might run, or estimate the pose of a player in a real video frame. Each answers a different question.

| What do you want to see? | Start with | Where the positions come from |
| --- | --- | --- |
| A swing from preparation to follow-through | [Synthetic skeleton](#see-a-forehand-and-a-two-handed-backhand) | Handwritten rules place joints and rackets on a simulated court. |
| Several ways a rally might continue | [Synthetic rally](#compare-three-possible-returns) | A forecaster gets observations up to a chosen instant. The simulator supplies the later positions for comparison. |
| How a real player's body will move next | [Player transformer](#forecast-a-real-players-whole-body) | A network learned from measured motion capture of 16 league players. Each test player was hidden from training. |
| What the camera shows in an actual match | [Real match replay](#read-a-real-match-frame) | A person marked the ball in selected frames. Software estimates player poses and follows the ball between marks. |

Run the examples from the repository root with RogerNet's virtual environment.

## See a forehand and a two-handed backhand

```bash
.venv/bin/python -m rogernet skeleton demo --seed 0
```

Open `runs/skeleton_synthetic/latest/figures/storyboard_stroke_B.png`. Read the panels in time order and watch the second hand as the racket approaches the ball. The generator selects a simulated rally containing both stroke styles so you can compare them. The animation has access to all the simulated contact times while it places the limbs.

The run saves the positions in `motion.npz` and the joint names, units and movement rules in `motion.json`. Its checks include how much the feet slide on the court and how closely the racket meets the ball. These describe the animation's consistency. [Skeleton generator](../src/rogernet/skeleton/experiment.py) · [Movement checks](../src/rogernet/skeleton/metrics.py)

## Compare three possible returns

```bash
.venv/bin/python -m rogernet rally demo --k 3 --seed 0
```

Open `runs/rally_demo/latest_k3/report.pdf`. Find the **cutoff**, the last instant the forecaster can observe. All three paths start from the same evidence. Past that instant, handwritten shot and running rules generate three possible continuations. The demo assigns no probability to any one path.

In the same directory, `forecast.json` holds the guesses and `truth.json` holds what the simulator did after the cutoff. To explore learned forecasts, the `rally train` experiment predicts the players' ground positions and the ball together. The `rally multishot` experiment learns how the ball leaves the racket and uses flight physics between contacts. The results apply to simulated rallies. [Commands and recorded results](rally-continuation.md)

## Forecast a real player's whole body

```bash
.venv/bin/python -m rogernet motion train configs/motion_mocap_mirror.yaml --seed 0
```

The player transformer watches one second of a player's body and predicts all 17 joints for the next second. It learned from Tennis-MoCap, a laboratory recording made with reflective markers and infrared cameras at 100 frames per second. The recording covers 16 league players, six strokes and 46 minutes, with no ball and no opponent. Each player was predicted by a model trained without them. Four rounds of training gave every player one turn in the test group, and two other players chose when to stop training.

<img src="figures/player-motion/body-error-by-horizon.png" width="460" alt="Mean joint error rises with time ahead. The three networks overlap below motion matching, zero velocity and constant velocity.">

**Fig. 1. Error on players the model never saw.** Each pose is measured relative to its own pelvis, so the curve scores the swing rather than where the player walks. Lower is better. [Print figure](figures/player-motion/body-error-by-horizon.pdf) · [Numbers](figures/player-motion/error_by_horizon.csv)

| Method | 0.2 s ahead | 0.5 s ahead | 1.0 s ahead |
| :--- | ---: | ---: | ---: |
| Joint-token transformer | **54 mm** | **104 mm** | **135 mm** |
| Frame-token transformer | 59 mm | 107 mm | 137 mm |
| GRU | 60 mm | 109 mm | 138 mm |
| Motion matching (5 nearest past examples) | 67 mm | 126 mm | 162 mm |
| Zero velocity (body freezes) | 83 mm | 156 mm | 196 mm |
| Constant velocity | 90 mm | 263 mm | 522 mm |

All three networks beat the simple guesses. They score within a few millimetres of each other at 0.5 and 1.0 seconds, with overlapping 95% intervals, so this test cannot rank them there. The joint-token transformer gives each joint its own token, so attention links body parts such as the wrist, shoulder and hips. It had the lowest validation loss and was chosen before the test scores were read. Adding left-right mirrored copies of the training swings lowered the validation loss of every network by 4 to 8 percent. The error grows fastest at the wrists: about 24 cm for the right wrist at 0.5 seconds, against 10 cm averaged over the body. [Scores with intervals](figures/player-motion/player-motion.json)

<img src="figures/player-motion/heldout-forehand.png" width="460" alt="Three front-view skeletons: the forecast stays close at 0.2 seconds and misses the swinging arm at 0.5 seconds.">

**Fig. 2. A held-out forehand.** The example is the first test forehand in file order, cut nearest 5.0 seconds. At 0.5 seconds the measured arm swings outward while the forecast keeps it near the body. A model that gives one answer cannot know when the next swing starts, so it drifts toward an average pose. [Print figure](figures/player-motion/heldout-forehand.pdf)

The run folder adds per-joint, per-stroke and per-player errors, training curves, a two-view storyboard and a PDF report. Predicted bone lengths drift by about 3 cm at one second because nothing tells the network that bones are rigid. Lab strokes repeated in a series are more regular than match play. Match footage gives estimated 2D poses, so the model would need retraining on detected poses with the ball as an extra input. [Reader and units](../src/rogernet/motion/mocap.py) · [Networks](../src/rogernet/motion/nets.py) · [Scoring](../src/rogernet/motion/evaluate.py)

## Read a real match frame

On a Mac with Swift command-line tools, use a local RacketVision clip registered in the project inventory with its timing and labels. The viewer also needs the inventoried training clips and labels to build its library of possible ball paths. The 3D pose view requires macOS 14 or later. [Data acquisition report](acquisition-report.md)

```bash
.venv/bin/python -m rogernet match-view match100_000 --at 1.0 --snapshot
```

The command saves the first frame at or after one second that has a human ball mark and a two-second forecast. Look under `outputs/match_view/` for the file ending in `_figure.png` or its print-ready PDF. Both show the diagram without footage. The adjacent JSON records the frame, coordinates and training clip that supplied the path. Keep the video and the overlay that contains a broadcast frame local.

| In the replay | How to read it |
| --- | --- |
| Ball marker and trail | A filled marker is a human label for this frame. An outline is an estimate between labels. |
| Stick figures and 3D panel | Apple Vision estimates each player's joints from the current frame. Each 3D figure is centred on its own hips. Distances between the two drawings have no on-court meaning. |
| Short forecast at +0.2 seconds | When there is no supported two-second path, the panel can show a shorter guess. It identifies whether the guess comes from the trained ball model or recent speed and direction. The trained model uses human ball labels through the current frame. |
| Two-second path, when available | RogerNet looks for a similarly moving ball in a different training match. It places that historical path at the ball's current position. The solid line follows the outgoing portion and the dashed line follows a possible return. The bend marks a change of direction in the picture. Actual contact time and ball height are unknown. |

For moving playback, run the same command without `--snapshot`. The forecast updates as frames arrive. Press **Space** to pause, **← / →** to rotate the pose view and **Q** to close. [Playback controls](../src/rogernet/match_view/playback.py) · [How RogerNet finds a similar ball path](../src/rogernet/match_view/trajectory.py)
