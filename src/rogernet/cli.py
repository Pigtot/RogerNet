# Dispatch RogerNet's data, experiment and match-view commands. See python -m rogernet --help.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rogernet import motion_commands
from rogernet.acquisition import command as acquisition_command
from rogernet.match_view import command as match_command


def _cmd_env(a: argparse.Namespace) -> None:
    from rogernet import envrecord
    print(json.dumps(envrecord.write(), indent=1))


def _cmd_smoke(a: argparse.Namespace) -> None:
    from rogernet import bench
    bench.smoke()


def _cmd_run(a: argparse.Namespace) -> None:
    name = Path(a.config).stem
    if name.startswith("m2"):
        from rogernet.experiments import m2_racketvision
        print(m2_racketvision.run(a.config, seed=a.seed, device=a.device, backend=a.backend,
                                  live=a.live, racket_ablation=a.racket_ablation,
                                  cross_attention=a.cross_attention, image_position=a.image_position))
        return
    if a.live:
        sys.exit("--live is available for the RacketVision experiment (configs/m2_racketvision.yaml)")
    if a.racket_ablation:
        sys.exit("--racket-ablation is available for configs/m2_racketvision.yaml")
    if a.cross_attention:
        sys.exit("--cross-attention is available for configs/m2_racketvision.yaml")
    if a.image_position:
        sys.exit("--image-position is available for RacketVision experiments")
    if name == "forecast_benchmark":
        from rogernet.experiments import forecast_benchmark

        print(forecast_benchmark.run(a.config, a.backend, seed=a.seed, device=a.device))
        return
    if name.startswith("m3"):  # training diagnostics: transformer vs GRU vs conditional PINN (torch only)
        from rogernet.experiments import m3_diagnostics
        if a.backend not in (None, "torch"):
            sys.exit("m3 diagnostics need per-step torch autograd: use the torch backend")
        m3_diagnostics.run(a.config, seed=a.seed, device=a.device)
        return
    from rogernet.experiments import m1_synthetic
    if not name.startswith("m1"):
        sys.exit(f"no experiment runner for {a.config} yet")
    m1_synthetic.run(a.config, seed=a.seed, device=a.device, backend=a.backend)


def _cmd_plot(a: argparse.Namespace) -> None:
    import yaml
    run = Path(a.run_dir)
    exp = yaml.safe_load((run / "config.yaml").read_text()).get("experiment", "")
    if exp == "forecast_benchmark" or (run / "paired.csv").is_file():
        from rogernet.plotting import network_benchmark

        network_benchmark.plot(run)
        print(run / "network-comparison.png")
        return
    if exp.startswith("m2"):
        from rogernet.experiments import m2_racketvision
        for p in m2_racketvision.plot(run):
            print(p)
        return
    if exp.startswith("m3"):
        from rogernet.plotting import diagnostics_figures as figs
    else:
        from rogernet.plotting import m1_figures as figs
    for p in figs.make_all(run):
        print(p)


def _cmd_guide(a: argparse.Namespace) -> None:
    from rogernet.plotting import guide
    print(guide.build(Path(a.run_dir) if a.run_dir else None))


def _cmd_accel(a: argparse.Namespace) -> None:
    from rogernet import accel
    accel.run()


def _cmd_bench(a: argparse.Namespace) -> None:
    from rogernet import bench
    bench.benchmark(steps=a.steps, device=a.device)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="rogernet", description="Tennis Forecast Lab")
    sub = p.add_subparsers(dest="cmd", required=True)

    acquisition_command.register(sub)
    sub.add_parser("env", help="exact environment record").set_defaults(func=_cmd_env)
    sub.add_parser("smoke", help="CPU + MPS smoke training").set_defaults(func=_cmd_smoke)
    q = sub.add_parser("run", help="run an experiment config end to end (data → models → figures)")
    q.add_argument("config", help="e.g. configs/m1_synthetic.yaml")
    q.add_argument("--seed", type=int, default=None, help="override the master seed")
    q.add_argument("--device", default=None, help="override train.device: cpu | mps | auto (torch backend)")
    q.add_argument("--backend", default=None, choices=["torch", "mlx"], help="override train.backend")
    q.add_argument("--live", action="store_true", help="M2: refresh a validation forecast and loss PNG while training")
    q.add_argument("--racket-ablation", action="store_true",
                   help="M2: compare matching models with and without past manual racket keypoints")
    q.add_argument("--cross-attention", action="store_true",
                   help="M2: add the cross-attention transformer and its ball-only control")
    q.add_argument("--image-position", choices=["observed", "masked"],
                   help="M2: include the last visible image position, or zero the same two inputs")
    q.set_defaults(func=_cmd_run)
    q = sub.add_parser("plot", help="redraw a run's figures from its saved CSV/log files")
    q.add_argument("run_dir", help="e.g. runs/m1_synthetic/latest")
    q.set_defaults(func=_cmd_plot)
    q = sub.add_parser("guide", help="build the illustrated PDF guide from real run outputs")
    q.add_argument("run_dir", nargs="?", default=None, help="default: runs/m1_synthetic/latest")
    q.set_defaults(func=_cmd_guide)

    sub.add_parser("accel", help="CPU vs GPU (MPS, MLX) vs Neural Engine (Core ML) benchmark").set_defaults(
        func=_cmd_accel)
    q = sub.add_parser("bench", help="timed training benchmark")
    q.add_argument("--steps", type=int, default=100)
    q.add_argument("--device", default="auto")
    q.set_defaults(func=_cmd_bench)

    motion_commands.register(sub)
    match_command.register(sub)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
