# CLI entry points for the synthetic rally experiments, the skeleton renderer and the
# player-motion transformer trained on measured motion capture.
# Lazy imports keep model backends and plotting out of command discovery.

import argparse
from pathlib import Path


def _rally_demo(args: argparse.Namespace) -> None:
    from rogernet.rally.experiment import demo

    print(demo(k=args.k, seed=args.seed, max_contacts=args.max_contacts, horizon_s=args.horizon_s))


def _rally_train(args: argparse.Namespace) -> None:
    from rogernet.rally.joint_experiment import run

    print(run(args.config, seed=args.seed, quick=args.quick))


def _multishot(args: argparse.Namespace) -> None:
    from rogernet.rally.multishot import run

    print(run(seed=args.seed, quick=args.quick))


def _render_forecast(args: argparse.Namespace) -> None:
    from rogernet.rally.experiment import rerender

    print(rerender(args.forecast, args.truth))


def _skeleton_demo(args: argparse.Namespace) -> None:
    from rogernet.skeleton.experiment import demo

    print(demo(seed=args.seed, mp4=args.mp4))


def _render_skeleton(args: argparse.Namespace) -> None:
    from rogernet.skeleton.experiment import rerender

    for path in rerender(args.run_dir, mp4=args.mp4):
        print(path)


def _motion_train(args: argparse.Namespace) -> None:
    from rogernet.motion.experiment import run

    print(run(args.config, seed=args.seed, quick=args.quick))


def _motion_plot(args: argparse.Namespace) -> None:
    from rogernet.motion.plots import make_all

    for path in make_all(args.run_dir):
        print(path)


def register(commands) -> None:
    rally = commands.add_parser(
        "rally", help="forecast a synthetic rally for both players and the ball"
    )
    actions = rally.add_subparsers(dest="action", required=True)

    demo = actions.add_parser("demo", help="generate procedural continuations and figures")
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--k", type=int, default=3, help="number of candidates (default 3)")
    demo.add_argument("--max-contacts", type=int, default=3, help="limit future racket contacts")
    demo.add_argument("--horizon-s", type=float, default=3.0, help="seconds after the cutoff")
    demo.set_defaults(func=_rally_demo)

    train = actions.add_parser("train", help="train and compare joint rally forecasters")
    train.add_argument(
        "config",
        nargs="?",
        default="configs/rally_joint.yaml",
        help="training YAML (default %(default)s)",
    )
    train.add_argument("--seed", type=int, help="override the config seed")
    train.add_argument("--quick", action="store_true", help="run a small smoke experiment")
    train.set_defaults(func=_rally_train)

    multishot = actions.add_parser("multishot", help="roll out the learned shot model")
    multishot.add_argument("--seed", type=int, default=0)
    multishot.add_argument("--quick", action="store_true", help="run a small smoke experiment")
    multishot.set_defaults(func=_multishot)

    render = actions.add_parser("render", help="redraw figures from a saved forecast")
    render.add_argument("forecast", type=Path, help="path to forecast.json")
    render.add_argument("--truth", type=Path, help="path to the matching truth.json for comparison")
    render.set_defaults(func=_render_forecast)

    skeleton = commands.add_parser(
        "skeleton", help="render synthetic players, rackets, and ball in 3D"
    )
    actions = skeleton.add_subparsers(dest="action", required=True)
    demo = actions.add_parser("demo", help="generate a synthetic rally with articulated players")
    demo.add_argument("--seed", type=int, default=0)
    demo.set_defaults(func=_skeleton_demo)
    render = actions.add_parser("render", help="redraw a saved skeletal rally")
    render.add_argument(
        "run_dir",
        type=Path,
        nargs="?",
        default=Path("runs/skeleton_synthetic/latest"),
        help="directory with saved motion (default %(default)s)",
    )
    render.set_defaults(func=_render_skeleton)
    for parser in (demo, render):
        parser.add_argument(
            "--mp4", action="store_true", help="also write an offline MP4 using ffmpeg"
        )

    motion = commands.add_parser(
        "motion", help="forecast a player's whole body from measured motion capture"
    )
    actions = motion.add_subparsers(dest="action", required=True)
    train = actions.add_parser("train", help="train the player transformer and baselines")
    train.add_argument(
        "config",
        nargs="?",
        default="configs/motion_mocap.yaml",
        help="training YAML (default %(default)s)",
    )
    train.add_argument("--seed", type=int, help="override the config seed")
    train.add_argument("--quick", action="store_true", help="run a small smoke experiment")
    train.set_defaults(func=_motion_train)
    plot = actions.add_parser("plot", help="redraw figures and the PDF from a saved run")
    plot.add_argument(
        "run_dir",
        type=Path,
        nargs="?",
        default=Path("runs/motion_mocap/latest"),
        help="run directory (default %(default)s)",
    )
    plot.set_defaults(func=_motion_plot)
