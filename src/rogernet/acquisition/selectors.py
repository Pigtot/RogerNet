# ------------------------------------------------------------
# selectors.py — choose a SMALL, COMPLETE subset of a big dataset.
#
# CalTennis is 120 GB. Its metadata_mini.jsonl lists videos with fields
# video, timestamps, calibration, session_id, video_id. A "session" is
# several synchronized cameras filming the same play. We keep all views of
# one session together (so train/test can't split one moment across sets)
# and pick the smallest session whose files all exist and fit the budget.
# ------------------------------------------------------------

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def caltennis_sessions(metadata_jsonl: Path, tree: dict) -> list[dict]:
    """Group mini-index rows by session; report bytes + completeness per session."""
    rows = [json.loads(line) for line in metadata_jsonl.read_text().splitlines() if line.strip()]
    sessions: dict[str, dict] = defaultdict(lambda: {"paths": [], "bytes": 0, "missing": []})
    for r in rows:
        s = sessions[r["session_id"]]
        s["session_id"] = r["session_id"]
        for key in ("video", "timestamps", "calibration"):
            p = r[key]
            if p in tree:
                s["paths"].append(p)
                s["bytes"] += int(tree[p].size)
            else:
                s["missing"].append(p)
        s.setdefault("video_ids", []).append(r["video_id"])
    return sorted(sessions.values(), key=lambda s: s["bytes"])


def racketvision_clip_patterns(tree: dict, limit: int | None, racket_per_frame: bool = False) -> list[str]:
    """Glob patterns for `limit` tennis clips (first rally of different matches) + companions.

    A clip "tennis/videos/match100_000.mp4" pairs with:
      tennis/all/match100/csv/000_ball.csv       (sparse manual ball labels)
      tennis/all/match100/racket/000/*.json      (sparse manual racket labels)
      tennis/interp_ball/match100/000/results.csv  (interpolated ball track)
      tennis/merged_racket/match100/000/result.json (merged racket track)
    plus the shared split/metadata files in tennis/info/ and the README.
    limit=None selects every tennis clip.

    racket_per_frame=False skips tennis/all/<match>/racket/<rally>/*.json: on 2026-11-30 all
    5,013 such files we downloaded were value-for-value identical to the racket annotations in
    tennis/info/{train,val,test}_coco.json (7,395 racket frames in both), and fetching ~7k tiny
    files triggers Hub rate limits. Racket labels are read from the COCO files instead.
    """
    videos = sorted(p for p in tree if p.startswith("tennis/videos/") and p.endswith(".mp4"))
    if limit is not None:
        picked, seen = [], set()
        for v in videos:  # one clip per match first, for variety
            match = v.split("/")[-1].rsplit("_", 1)[0]
            if match not in seen:
                picked.append(v)
                seen.add(match)
            if len(picked) == limit:
                break
        videos = picked
    pats = ["README.md", "tennis/info/*"]
    for v in videos:
        stem = v.split("/")[-1][:-4]
        match, rally = stem.rsplit("_", 1)
        pats += [v, f"tennis/all/{match}/csv/{rally}_*",
                 f"tennis/interp_ball/{match}/{rally}/*", f"tennis/merged_racket/{match}/{rally}/*"]
        if racket_per_frame:
            pats.append(f"tennis/all/{match}/racket/{rally}/*")
    return pats


def caltennis_smallest_complete_session(metadata_jsonl: Path, tree: dict, max_bytes: int) -> dict:
    """Smallest session with no missing files that fits max_bytes."""
    for s in caltennis_sessions(metadata_jsonl, tree):
        if not s["missing"] and s["bytes"] <= max_bytes:
            return s
    raise RuntimeError("No complete CalTennis mini session fits the remaining budget.")
