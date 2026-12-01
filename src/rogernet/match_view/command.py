# Command-line controls for native match playback, pose preparation, and a local still.
from __future__ import annotations

import argparse
import math
from contextlib import closing


def register(commands):
    parser = commands.add_parser(
        "match-view", help="play a match with stick figures and one forecast"
    )
    parser.add_argument(
        "clip", nargs="?", help="inventoried RacketVision clip ID (default: match100_000)"
    )
    parser.add_argument(
        "--at",
        type=float,
        default=None,
        metavar="SECONDS",
        help="start showing forecasts at this time (default: replay 0 s, snapshot 1 s)",
    )
    parser.add_argument(
        "--characters",
        action="store_true",
        help="use schematic player characters instead of stick figures",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--evaluate", action="store_true", help="score timed ball trajectories on held-out matches"
    )
    mode.add_argument(
        "--prepare", action="store_true", help="cache all player poses for smooth replay"
    )
    mode.add_argument(
        "--snapshot",
        action="store_true",
        help="save the first forecast frame as a local PNG with its data",
    )
    parser.set_defaults(func=run)


def run(args: argparse.Namespace):
    from rogernet.match_view.cache import open_poses
    from rogernet.match_view.source import DEFAULT_CLIP, frames, open_clip

    try:
        if args.evaluate:
            from rogernet.match_view.evaluate import evaluate

            print(evaluate())
            return
        clip = open_clip(args.clip or DEFAULT_CLIP)
        if args.prepare:
            with open_poses(clip) as poses:
                if poses.cached:
                    print(
                        f"Player poses ready for all {len(clip.times_s)} frames of {clip.clip_id}."
                    )
                    return
                with closing(frames(clip)) as stream:
                    for frame in stream:
                        poses.detect(frame)
                        if (frame.index + 1) % 50 == 0:
                            print(
                                f"Estimated poses for {frame.index + 1}/{len(clip.times_s)} frames",
                                flush=True,
                            )
            print(f"Prepared {clip.clip_id} for playback.")
            return
        after = args.at if args.at is not None else (1.0 if args.snapshot else 0.0)
        if not math.isfinite(after) or not 0 <= after <= clip.times_s[-1]:
            raise ValueError(f"--at must be between 0 and {clip.times_s[-1]:.2f} seconds.")
        from rogernet.match_view.short_horizon import load_short_horizon
        from rogernet.match_view.trajectory import load_trajectories

        predictor = load_short_horizon()
        trajectories = load_trajectories(clip.clip_id)
        if args.snapshot:
            from rogernet.match_view.snapshot import snapshot

            snapshot(clip, after, predictor, trajectories, characters=args.characters)
        else:
            from rogernet.match_view.playback import play

            play(clip, after, predictor, characters=args.characters, trajectory_model=trajectories)
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"Match view: {exc}") from exc
