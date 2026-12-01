# Dispatch RogerNet's data, experiment and match-view commands. See python -m rogernet --help.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rogernet import motion_commands
from rogernet.match_view import command as match_command


def _cmd_acquire(a: argparse.Namespace) -> None:
    from rogernet.acquisition import budget, git_source, hf, selectors
    from rogernet.config import project_root, sources

    if a.action == "youtube":
        from rogernet.acquisition import youtube
        youtube.fetch(a.target, a.permission, budget_gb=a.budget_gb, dry_run=a.dry_run,
                      max_filesize_mb=a.max_filesize_mb)
        return
    if a.action == "http":
        from rogernet.acquisition import http
        http.fetch(a.target, a.basis, budget_gb=a.budget_gb)
        return
    if a.action == "local":
        from rogernet.acquisition import local
        print(local.import_video(a.target, note=a.note, copy=a.copy))
        return

    src = sources()[a.target]
    if src.get("status", "").startswith("deferred"):
        sys.exit(f"{a.target} is {src['status']}: see configs/sources.yaml")
    dry = a.dry_run or a.action == "plan"
    if src["kind"] == "release-files":
        from rogernet.acquisition import release_files
        if a.revision and a.revision != src["revision"]:
            sys.exit("The selected files and their hashes are pinned together in configs/sources.yaml")
        release_files.fetch(a.target, src, budget_gb=a.budget_gb, dry_run=dry)
        return
    if src["kind"] == "git":
        git_source.fetch(a.target, src["repo"], src["local_dir"], budget_gb=a.budget_gb, dry_run=dry)
        return

    # --- Hugging Face sources ---
    revision, tree = hf.discover(src["repo_id"], src["repo_type"], a.revision or src.get("revision"))
    if a.target == "racketvision-tennis":
        pats = selectors.racketvision_clip_patterns(tree, a.limit_videos, a.racket_per_frame)
        plan = hf.make_plan(a.target, src["repo_id"], src["local_dir"], allow_patterns=pats,
                            revision=revision, tree=tree)
    elif a.target == "caltennis":
        # metadata first (tiny), then the smallest complete session that fits the budget
        meta = hf.make_plan(a.target, src["repo_id"], src["local_dir"],
                            paths=src["metadata_files"], revision=revision, tree=tree)
        hf.fetch(meta, budget_gb=a.budget_gb, dry_run=False)
        room = budget.check(0, a.budget_gb)
        session = selectors.caltennis_smallest_complete_session(
            project_root() / src["local_dir"] / "metadata_mini.jsonl", tree, room.limit - room.used)
        print(f"  chose session {session['session_id']}: {len(session['video_ids'])} camera views, "
              f"{session['bytes'] / 1e6:.1f} MB (smallest complete session in the mini index)")
        plan = hf.make_plan(a.target, src["repo_id"], src["local_dir"],
                            paths=src["metadata_files"] + session["paths"],
                            revision=revision, tree=tree)
        plan.notes.append(f"session={session['session_id']}")
    else:
        plan = hf.make_plan(a.target, src["repo_id"], src["local_dir"],
                            allow_patterns=src.get("allow_patterns"), revision=revision, tree=tree)
    print("  plan saved:", plan.save().relative_to(project_root()))
    for n in plan.notes:
        print("  note:", n)
    hf.fetch(plan, budget_gb=a.budget_gb, dry_run=dry)


def _cmd_probe(a: argparse.Namespace) -> None:
    from rogernet.acquisition import report
    report.probe_all(source=a.source, scenes=a.scenes, force=a.force)


def _cmd_audit(a: argparse.Namespace) -> None:
    from rogernet.acquisition import report
    report.audit_all()


def _cmd_contact(a: argparse.Namespace) -> None:
    from rogernet.plotting import contact_sheet
    contact_sheet.make_all(source=a.source)


def _cmd_report(a: argparse.Namespace) -> None:
    from rogernet.acquisition import report
    print(report.write_report())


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
                                  cross_attention=a.cross_attention))
        return
    if a.live:
        sys.exit("--live is available for the RacketVision experiment (configs/m2_racketvision.yaml)")
    if a.racket_ablation:
        sys.exit("--racket-ablation is available for configs/m2_racketvision.yaml")
    if a.cross_attention:
        sys.exit("--cross-attention is available for configs/m2_racketvision.yaml")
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

    q = sub.add_parser("acquire", help="plan/fetch data within the transfer budget")
    q.add_argument("action", choices=["plan", "fetch", "youtube", "http", "local"])
    q.add_argument("target", help="source id from configs/sources.yaml, or a URL / file path")
    q.add_argument("--limit-videos", type=int, default=None, help="RacketVision: first N clips")
    q.add_argument("--racket-per-frame", action="store_true",
                   help="RacketVision: also fetch per-frame racket JSONs (duplicates of info/*_coco.json)")
    q.add_argument("--revision", default=None, help="pin a specific Hub revision")
    q.add_argument("--budget-gb", type=float, default=None)
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--permission", default="creative-commons", help="youtube permission basis")
    q.add_argument("--max-filesize-mb", type=int, default=None, help="youtube: per-file cap for this call")
    q.add_argument("--basis", default="", help="http: written permission basis")
    q.add_argument("--note", default="", help="local: where the footage came from")
    q.add_argument("--copy", action="store_true", help="local: copy into data/raw/local/")
    q.set_defaults(func=_cmd_acquire)

    q = sub.add_parser("probe", help="ffprobe/ffmpeg checks on inventoried videos")
    q.add_argument("--source", default=None)
    q.add_argument("--scenes", action="store_true", help="also detect camera cuts (slower)")
    q.add_argument("--force", action="store_true", help="re-probe already probed files")
    q.set_defaults(func=_cmd_probe)

    sub.add_parser("audit", help="annotations vs decoded videos").set_defaults(func=_cmd_audit)

    q = sub.add_parser("contact-sheet", help="static frame grids for review")
    q.add_argument("--source", default=None)
    q.set_defaults(func=_cmd_contact)

    sub.add_parser("report", help="plain-language acquisition report").set_defaults(func=_cmd_report)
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
