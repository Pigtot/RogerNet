# Register RogerNet's commands for acquiring, checking and reporting on local datasets.

from __future__ import annotations

import argparse
import sys


def _cmd_acquire(a: argparse.Namespace) -> None:
    from rogernet.acquisition import budget, git_source, hf, selectors
    from rogernet.config import project_root, sources

    if a.action == "youtube":
        from rogernet.acquisition import youtube

        youtube.fetch(
            a.target,
            a.permission,
            budget_gb=a.budget_gb,
            dry_run=a.dry_run,
            max_filesize_mb=a.max_filesize_mb,
        )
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
            sys.exit(
                "The selected files and their hashes are pinned together in configs/sources.yaml"
            )
        release_files.fetch(a.target, src, budget_gb=a.budget_gb, dry_run=dry)
        return
    if src["kind"] == "git":
        git_source.fetch(
            a.target, src["repo"], src["local_dir"], budget_gb=a.budget_gb, dry_run=dry
        )
        return

    # --- Hugging Face sources ---
    revision, tree = hf.discover(
        src["repo_id"], src["repo_type"], a.revision or src.get("revision")
    )
    if a.target == "racketvision-tennis":
        pats = selectors.racketvision_clip_patterns(tree, a.limit_videos, a.racket_per_frame)
        plan = hf.make_plan(
            a.target,
            src["repo_id"],
            src["local_dir"],
            allow_patterns=pats,
            revision=revision,
            tree=tree,
        )
    elif a.target == "caltennis":
        # metadata first (tiny), then the smallest complete session that fits the budget
        meta = hf.make_plan(
            a.target,
            src["repo_id"],
            src["local_dir"],
            paths=src["metadata_files"],
            revision=revision,
            tree=tree,
        )
        hf.fetch(meta, budget_gb=a.budget_gb, dry_run=False)
        room = budget.check(0, a.budget_gb)
        session = selectors.caltennis_smallest_complete_session(
            project_root() / src["local_dir"] / "metadata_mini.jsonl", tree, room.limit - room.used
        )
        print(
            f"  chose session {session['session_id']}: {len(session['video_ids'])} camera views, "
            f"{session['bytes'] / 1e6:.1f} MB (smallest complete session in the mini index)"
        )
        plan = hf.make_plan(
            a.target,
            src["repo_id"],
            src["local_dir"],
            paths=src["metadata_files"] + session["paths"],
            revision=revision,
            tree=tree,
        )
        plan.notes.append(f"session={session['session_id']}")
    else:
        plan = hf.make_plan(
            a.target,
            src["repo_id"],
            src["local_dir"],
            allow_patterns=src.get("allow_patterns"),
            revision=revision,
            tree=tree,
        )
    print("  plan saved:", plan.save().relative_to(project_root()))
    for n in plan.notes:
        print("  note:", n)
    if a.target == "ace-bounce-coordinates" and not dry:
        from rogernet.acquisition.coordinate_pack import fetch

        fetch(plan, budget_gb=a.budget_gb)
    else:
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


def register(sub) -> None:
    q = sub.add_parser("acquire", help="plan/fetch data within the transfer budget")
    q.add_argument("action", choices=["plan", "fetch", "youtube", "http", "local"])
    q.add_argument("target", help="source id from configs/sources.yaml, or a URL / file path")
    q.add_argument("--limit-videos", type=int, default=None, help="RacketVision: first N clips")
    q.add_argument(
        "--racket-per-frame",
        action="store_true",
        help="RacketVision: also fetch per-frame racket JSONs (duplicates of info/*_coco.json)",
    )
    q.add_argument("--revision", default=None, help="pin a specific Hub revision")
    q.add_argument("--budget-gb", type=float, default=None)
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--permission", default="creative-commons", help="youtube permission basis")
    q.add_argument(
        "--max-filesize-mb", type=int, default=None, help="youtube: per-file cap for this call"
    )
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

    sub.add_parser("report", help="plain-language acquisition report").set_defaults(
        func=_cmd_report
    )
