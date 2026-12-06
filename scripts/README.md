# RogerNet scripts

Run commands from the repository root with `.venv/bin/python`. For a first training run, follow the [quick start](../README.md#run-a-first-experiment). Most replay and scoring scripts need private recordings or saved predictions. For the matching native scanners and replay binaries, use the [Studio research branch](https://github.com/Pigtot/RogerNet/tree/codex/rogernet-studio-research).

| Task | Where to start |
| --- | --- |
| Build the Mac app or prepare a review archive | [Build instructions](../macos/RogerNet/README.md) |
| Watch training | [Live preview](../docs/forecast-experiments.md) or the local [training launcher](live_descent.command) |
| Prepare footage and replay inputs | [replay/](replay/) contains scanners, preparation scripts and paired reports. Follow the [racket replay preparation](replay/prepare_racket_hit_replay.py) for the order of operations. |
| Score a prediction against later observations | [scoring/](scoring/) contains the checks and scorers. The [bounce comparison](scoring/evaluate_shot_bounces.py) shows how to compare two runs. |
| Redraw a saved result | [figures/](figures/) contains standalone plots. The moving court plot stays beside its [camera scorer](scoring/score_pan_tracking.py) because they share court coordinates. |

If you have an older command, keep the filename and add its folder. For example, run `.venv/bin/python scripts/scoring/score_viewer_trials.py --help`. Build, release, live training and image comparison commands still live directly in this directory.
