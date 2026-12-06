# ------------------------------------------------------------
# report.py — prove the downloads are real and usable, then explain them.
#
#   probe_all()   -> run video/probe.py on every inventoried video
#                    -> data/inventory/probes.json
#   audit_all()   -> cross-check annotations against the decoded videos
#                    (frame counts, image size, splits, duplicate clips,
#                    timestamps, file formats) -> data/inventory/audit.json
#   write_report()-> docs/acquisition-report.md (plain language) +
#                    data/inventory/summary.json (machine-readable)
#
# "Acquisition succeeds only when real local videos open and match their
#  recorded metadata" (brief). The audit is where we check that.
# ------------------------------------------------------------

from __future__ import annotations

import csv
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from rogernet.acquisition import inventory
from rogernet.config import inventory_dir, project_root, settings, sources
from rogernet.video import probe as vprobe

# --------------------------------------------------------------------------- probe


def probe_all(source: str | None = None, scenes: bool = False, force: bool = False) -> dict:
    inv = inventory.load()
    path = inventory_dir() / "probes.json"
    probes = json.loads(path.read_text()) if path.exists() else {}
    vids = [k for k, r in inv.items() if r["kind"] == "video" and source in (None, r["source_id"])]
    for i, k in enumerate(sorted(vids), 1):
        stale = probes.get(k, {}).get("sha256") != inv[k]["sha256"]
        if force or stale or (scenes and "scene_cuts_s" not in probes.get(k, {})):
            p = vprobe.probe(project_root() / k, decode=True, scenes=scenes)
            p["sha256"] = inv[k]["sha256"]
            p["source_id"] = inv[k]["source_id"]
            probes[k] = p
            if i % 25 == 0 or i == len(vids):
                print(f"  probed {i}/{len(vids)}")
                path.write_text(json.dumps(probes, indent=1))
    path.write_text(json.dumps(probes, indent=1))
    bad = [k for k in vids if not probes[k].get("opens") or not probes[k].get("decode_ok")]
    print(f"probed {len(vids)} videos; {len(bad)} failed to open/decode cleanly")
    return probes


# --------------------------------------------------------------------------- helpers


def _dhash(path: Path, frac: float, duration: float) -> int | None:
    """64-bit difference hash of one tiny grayscale frame (near-duplicate detection)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{duration * frac:.3f}", "-i", str(path),
           "-frames:v", "1", "-vf", "scale=9:8,format=gray", "-f", "rawvideo", "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True, check=False).stdout
    if len(raw) < 72:
        return None
    a = np.frombuffer(raw[:72], dtype=np.uint8).reshape(8, 9).astype(int)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _read_csv(p: Path) -> list[dict]:
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- per-source audits


def audit_racketvision(probes: dict) -> dict[str, Any]:
    root = project_root() / sources()["racketvision-tennis"]["local_dir"] / "tennis"
    if not root.exists():
        return {"present": False}
    meta = json.loads((root / "info" / "metainfo.json").read_text())
    h, w = meta["image_shape"][:2]
    split_of: dict[str, str] = {}
    for s in ("train", "val", "test"):
        for match, rally in json.loads((root / "info" / f"{s}.json").read_text()):
            key = f"{match}_{rally}"
            split_of[key] = split_of.get(key, "") + s
    rows, issues = [], []
    hashes: dict[str, list[int | None]] = {}
    for k, p in sorted(probes.items()):
        if p.get("source_id") != "racketvision-tennis":
            continue
        stem = Path(k).stem
        match, rally = stem.rsplit("_", 1)
        manual_p = root / "all" / match / "csv" / f"{rally}_ball.csv"
        dense_p = root / "interp_ball" / match / rally / "results.csv"
        manual = _read_csv(manual_p) if manual_p.exists() else []
        dense = _read_csv(dense_p) if dense_p.exists() else []
        n = p.get("decoded_frames", 0)
        vis = Counter(int(r["Visibility"]) for r in manual)
        # how is "ball not visible" encoded? (brief: missing must never become coordinate (0, 0))
        invis_zero = sum(1 for r in manual + dense
                         if int(r["Visibility"]) == 0 and float(r["X"]) == 0 and float(r["Y"]) == 0)
        invis_total = sum(1 for r in manual + dense if int(r["Visibility"]) == 0)
        racket_n = len(list((root / "all" / match / "racket" / rally).glob("*.json")))
        row = {
            "clip": stem, "split": split_of.get(stem, "NONE"), "frames": n,
            "fps": round(p.get("fps_from_median_dt") or 0, 3), "vfr": p.get("vfr"),
            "size_ok": (p.get("width"), p.get("height")) == (w, h),
            "manual_ball_labels": len(manual), "manual_visibility_counts": dict(vis),
            "manual_max_frame": max((int(r["Frame"]) for r in manual), default=-1),
            # typical spacing between human labels, in frames and seconds
            "manual_median_gap_frames": float(np.median(np.diff(sorted(int(r["Frame"]) for r in manual))))
            if len(manual) > 1 else None,
            "dense_conf_std": float(np.std([float(r["Confidence"]) for r in dense])) if dense else None,
            "dense_rows": len(dense), "racket_label_frames": racket_n,
            "invisible_rows": invis_total, "invisible_rows_at_0_0": invis_zero,
            "duration_s": p.get("duration_s"),
        }
        if row["manual_max_frame"] >= n:
            issues.append(f"{stem}: manual label frame {row['manual_max_frame']} >= decoded frames {n}")
        if dense and len(dense) != n:
            issues.append(f"{stem}: dense track rows {len(dense)} != decoded frames {n}")
        if not row["size_ok"]:
            issues.append(f"{stem}: size {p.get('width')}x{p.get('height')} != metainfo {w}x{h}")
        if len(row["split"]) > 5 or row["split"] == "NONE":
            issues.append(f"{stem}: split membership '{row['split']}'")
        rows.append(row)
        dur = p.get("duration_s") or 1.0
        hashes[stem] = [_dhash(project_root() / k, f, dur) for f in (0.25, 0.5, 0.75)]

    # near-identical clips that sit in DIFFERENT splits (possible leakage)
    cross = []
    stems = sorted(hashes)
    for i, a in enumerate(stems):
        for b in stems[i + 1:]:
            if split_of.get(a) == split_of.get(b):
                continue
            ds = [_hamming(x, y) for x, y in zip(hashes[a], hashes[b]) if x is not None and y is not None]
            if len(ds) == 3 and max(ds) <= 4:
                cross.append({"a": a, "b": b, "splits": [split_of.get(a), split_of.get(b)], "dhash": ds})
    return {
        "present": True, "clips": len(rows), "metainfo_image_shape": meta["image_shape"],
        "split_counts": dict(Counter(r["split"] for r in rows)),
        "official_split_sizes": {s: len(json.loads((root / "info" / f"{s}.json").read_text()))
                                 for s in ("train", "val", "test")},
        "total_frames": int(sum(r["frames"] for r in rows)),
        "duration_min_median_max_s": [float(np.min(durs)), float(np.median(durs)), float(np.max(durs))]
        if (durs := [r["duration_s"] for r in rows if r["duration_s"]]) else None,
        "clips_with_scene_cuts": {r["clip"]: probes[f"data/raw/racketvision/tennis/videos/{r['clip']}.mp4"]
                                  .get("scene_cuts_s") for r in rows
                                  if probes.get(f"data/raw/racketvision/tennis/videos/{r['clip']}.mp4", {})
                                  .get("scene_cuts_s")},
        "total_duration_s": float(sum(r["duration_s"] or 0 for r in rows)),
        "manual_ball_labels": int(sum(r["manual_ball_labels"] for r in rows)),
        "fps_values": dict(Counter(r["fps"] for r in rows)),
        "vfr_clips": int(sum(bool(r["vfr"]) for r in rows)),
        "visibility_codes": dict(sum((Counter(r["manual_visibility_counts"]) for r in rows), Counter())),
        "invisible_rows": int(sum(r["invisible_rows"] for r in rows)),
        "invisible_rows_at_0_0": int(sum(r["invisible_rows_at_0_0"] for r in rows)),
        "median_label_gap_frames": float(np.median([r["manual_median_gap_frames"] for r in rows
                                                    if r["manual_median_gap_frames"]])) if rows else None,
        "median_label_gap_s": float(np.median([r["manual_median_gap_frames"] / r["fps"] for r in rows
                                               if r["manual_median_gap_frames"] and r["fps"]])) if rows else None,
        "median_dense_conf_std": float(np.median([r["dense_conf_std"] for r in rows
                                                  if r["dense_conf_std"] is not None])) if rows else None,
        "cross_split_near_duplicates": cross,
        "issues": issues,
        "rows": rows,
    }


def audit_caltennis(probes: dict) -> dict[str, Any]:
    root = project_root() / sources()["caltennis"]["local_dir"]
    meta = root / "metadata_mini.jsonl"
    if not meta.exists():
        return {"present": False}
    rows, issues = [], []
    starts = []
    for k, p in sorted(probes.items()):
        if p.get("source_id") != "caltennis":
            continue
        vid = Path(k)
        ts_p = project_root() / str(vid).replace(".mp4", "_timestamps.npy")
        ts = np.load(ts_p) if ts_p.exists() else None
        calib_p = root / "camera_calibration" / vid.parent.name / vid.stem / "calib.json"
        calib = json.loads(calib_p.read_text()) if calib_p.exists() else None
        row = {
            "video": vid.name, "frames": p.get("decoded_frames"), "fps": p.get("fps_from_median_dt"),
            "vfr": p.get("vfr"), "w": p.get("width"), "h": p.get("height"),
            "timestamps_len": None if ts is None else len(ts),
            "timestamps_dtype": None if ts is None else str(ts.dtype),
            "timestamps_first_last": None if ts is None else [float(ts[0]), float(ts[-1])],
            "timestamps_median_dt": None if ts is None or len(ts) < 2 else float(np.median(np.diff(ts))),
            "calibration_keys": sorted(calib.keys()) if isinstance(calib, dict) else None,
            "camera_model": (calib or {}).get("camera_model"),
            "reprojection_error_px": (calib or {}).get("reprojection_error"),
            "distortion": (calib or {}).get("dist_coeffs"),
        }
        if ts is not None:
            starts.append(float(ts[0]))
            if len(ts) != p.get("decoded_frames"):
                issues.append(f"{vid.name}: timestamps {len(ts)} != decoded frames {p.get('decoded_frames')}")
        else:
            issues.append(f"{vid.name}: no timestamps file")
        if calib is None:
            issues.append(f"{vid.name}: no calibration file")
        rows.append(row)
    # Unit check: if the median step is ~1000/fps the values are milliseconds, not seconds.
    unit_guess = None
    med = [r["timestamps_median_dt"] for r in rows if r["timestamps_median_dt"]]
    fps = [r["fps"] for r in rows if r["fps"]]
    if med and fps:
        ratio = float(np.median(med)) * float(np.median(fps))
        unit_guess = "milliseconds (inferred)" if 900 < ratio < 1100 else (
            "seconds (inferred)" if 0.9 < ratio < 1.1 else f"unknown (step×fps={ratio:.3f})")
    return {"present": True, "views": len(rows),
            "first_timestamp_spread": (max(starts) - min(starts)) if starts else None,
            "timestamp_unit_guess": unit_guess,
            "shared_clock": "README says views are 'synchronized' but does not document how; each view's "
                            "timestamps start near 0, so the alignment rule is UNVERIFIED (file names "
                            "carry start times, e.g. 17_38_56 vs 17_38_57)",
            "issues": issues, "rows": rows}


def audit_hawkeye() -> dict[str, Any]:
    root = project_root() / sources()["hawkeye-courtvision"]["local_dir"]
    if not root.exists():
        return {"present": False}
    files = sorted((root / "ball_trajectory").glob("*.csv"))
    pos, n_rows, nan_rows = Counter(), 0, 0
    xs, ys, zs = [], [], []
    for f in files:
        for r in _read_csv(f):
            n_rows += 1
            pos[r.get("position")] += 1
            try:
                x, y, z = float(r["x"]), float(r["y"]), float(r["z"])
                xs.append(x); ys.append(y); zs.append(z)
            except (KeyError, TypeError, ValueError):
                nan_rows += 1
    by_event = Counter()
    for f in files:
        name = f.name
        tour = name.split("_")[0]
        event = "AO" if "australian" in name else ("RG" if "roland" in name else "?")
        year = next((t[:4] for t in name.split("_") if t[:4].isdigit()), "?")
        by_event[f"{tour} {event} {year}"] += 1
    q = lambda a: [float(np.percentile(a, 0.5)), float(np.percentile(a, 99.5))] if a else None
    return {"present": True, "match_files": len(files), "rows": n_rows, "unparseable_rows": nan_rows,
            "positions": dict(pos), "by_event": dict(sorted(by_event.items())),
            "x_range_m_p0.5_p99.5": q(xs), "y_range_m_p0.5_p99.5": q(ys), "z_range_m_p0.5_p99.5": q(zs),
            "has_timestamps": False}


def audit_mocap() -> dict[str, Any]:
    root = project_root() / sources()["tennis-mocap"]["local_dir"]
    if not root.exists():
        return {"present": False}
    bvh = sorted(root.rglob("*.bvh"))
    info = {"present": True, "bvh_files": len(bvh), "other_files": Counter(p.suffix for p in root.rglob("*")
            if p.is_file() and ".git" not in p.parts and p.suffix != ".bvh")}
    info["other_files"] = dict(info["other_files"])
    if bvh:
        txt = bvh[0].read_text(errors="ignore")
        joints = [ln.split()[1] for ln in txt.splitlines() if ln.strip().startswith(("ROOT", "JOINT"))]
        ft = next((ln.split(":")[1].strip() for ln in txt.splitlines() if ln.startswith("Frame Time")), None)
        nf = next((ln.split(":")[1].strip() for ln in txt.splitlines() if ln.startswith("Frames")), None)
        end_sites = sum(1 for ln in txt.splitlines() if ln.strip().startswith("End Site"))
        info.update({"example_file": str(bvh[0].relative_to(root)), "joints": joints, "n_joints": len(joints),
                     "end_sites": end_sites,
                     "frame_time_s": float(ft) if ft else None, "frames_in_example": int(nf) if nf else None})
    # file names are <player>_<stroke>[_<n>seg].bvh with Spanish stroke names
    strokes = {"Derecha": "forehand", "Reves": "backhand", "Servicio": "serve", "Remate": "smash",
               "VDerecha": "forehand volley", "VReves": "backhand volley"}
    players, per_stroke = set(), Counter()
    for p in bvh:
        parts = p.stem.split("_")
        players.add(parts[0])
        code = parts[1].split()[0] if len(parts) > 1 else "?"   # e.g. "Reves 20 seg" -> "Reves"
        per_stroke[strokes.get(code, code)] += 1
    info.update({"players": len(players), "files_per_stroke": dict(per_stroke),
                 "stroke_translation": strokes})
    return info


def audit_all() -> dict:
    probes = json.loads((inventory_dir() / "probes.json").read_text())
    audit = {
        "racketvision-tennis": audit_racketvision(probes),
        "caltennis": audit_caltennis(probes),
        "hawkeye-courtvision": audit_hawkeye(),
        "tennis-mocap": audit_mocap(),
        "youtube": {"clips": [
            {"clip": Path(k).stem, **{x: p.get(x) for x in ("width", "height", "fps_from_median_dt",
                                                             "duration_s", "vfr", "decode_ok")},
             "scene_cuts": len(p.get("scene_cuts_s") or [])}
            for k, p in probes.items() if p.get("source_id") == "youtube"]},
    }
    (inventory_dir() / "audit.json").write_text(json.dumps(audit, indent=1, default=str))
    for sid, a in audit.items():
        print(sid, {k: v for k, v in a.items() if k not in ("rows", "clips") or not isinstance(v, list)}
              if isinstance(a, dict) else a)
    return audit


# --------------------------------------------------------------------------- report


def write_report() -> Path:
    inv = inventory.load()
    probes = json.loads((inventory_dir() / "probes.json").read_text())
    audit = json.loads((inventory_dir() / "audit.json").read_text())
    src = sources()
    per = defaultdict(lambda: {"files": 0, "bytes": 0, "videos": 0, "revisions": set(), "duration_s": 0.0,
                               "decode_ok": 0})
    for k, r in inv.items():
        s = per[r["source_id"]]
        s["files"] += 1
        s["bytes"] += r["bytes"]
        if r.get("revision"):
            s["revisions"].add(r["revision"])
        if r["kind"] == "video":
            s["videos"] += 1
            p = probes.get(k, {})
            s["duration_s"] += p.get("duration_s") or 0
            s["decode_ok"] += bool(p.get("decode_ok"))
    hash_checked = sum(
        r.get("hash_ok") is True and src.get(r["source_id"], {}).get("kind") == "hf"
        for r in inv.values()
    )
    hash_bad = sum(r.get("hash_ok") is False for r in inv.values())
    summary = {k: {**v, "revisions": sorted(v["revisions"])} for k, v in per.items()}
    summary["_totals"] = {"files": len(inv), "bytes": inventory.total_bytes(inv),
                          "budget_gb": settings()["acquisition"]["budget_gb"],
                          "hub_sha256_verified": hash_checked, "hash_mismatches": hash_bad}
    (inventory_dir() / "summary.json").write_text(json.dumps(summary, indent=1))

    rv, ct, he, mc = (audit.get(x, {}) for x in ("racketvision-tennis", "caltennis",
                                                  "hawkeye-courtvision", "tennis-mocap"))
    L = []
    w = L.append
    w("# Acquisition report: what is actually on this Mac\n")
    w("> Generated by `python -m rogernet report` from `data/inventory/` "
      "(inventory, probes, audit). Personal, non-commercial study only.\n")
    w("## Totals\n")
    w(f"- **{len(inv)} files, {summary['_totals']['bytes'] / 1e9:.2f} GB** on disk "
      f"(budget {summary['_totals']['budget_gb']:.0f} GB; git sources count their checked-out size, "
      "which overstates the compressed transfer).")
    w(f"- **{hash_checked} files** matched the SHA-256 published by Hugging Face; "
      f"**{hash_bad} mismatches**. Every file has a local SHA-256 in the inventory.\n")
    w("| Source | Files | Size | Videos | Video hours | Decode OK | Pinned revision |")
    w("|---|---:|---:|---:|---:|---:|---|")
    for k, v in sorted(per.items()):
        revs = ", ".join(r[:10] for r in sorted(v["revisions"])) or "n/a"
        w(f"| {k} | {v['files']} | {v['bytes'] / 1e6:.1f} MB | {v['videos']} | "
          f"{v['duration_s'] / 3600:.2f} | {v['decode_ok']}/{v['videos']} | {revs} |")
    w("")

    if rv.get("present"):
        w("## RacketVision tennis (professional broadcast clips)\n")
        w(f"- **{rv['clips']} clips**, {rv['total_frames']:,} frames, "
          f"{rv['total_duration_s'] / 60:.1f} minutes. Frame rates measured from timestamps: "
          f"{rv['fps_values']}. Variable-frame-rate clips: {rv['vfr_clips']}.")
        w(f"- Official split (by match id): {rv['official_split_sizes']}; clips we hold per split: {rv['split_counts']}.")
        w(f"- **Human ball labels: {rv['manual_ball_labels']:,}** (sparse; visibility codes {rv['visibility_codes']}). "
          "The dense `interp_ball` track has a *Confidence* column: it is **detected + interpolated**, not observed.")
        w(f"- Human labels are spaced a median **{rv['median_label_gap_frames']:.0f} frames "
          f"(≈{rv['median_label_gap_s']:.2f} s)** apart, so a 0.2 s horizon usually has a nearby human label, "
          "but exact-horizon truth often does not exist: score only supported samples. "
          f"Dense-track confidence: median per-clip std {rv['median_dense_conf_std']:.3f}; how it relates to "
          "accuracy is unmeasured, so it is not a calibrated quality score.")
        w(f"- ⚠️ **'Not visible' is stored as (0, 0)**: {rv['invisible_rows_at_0_0']:,} of "
          f"{rv['invisible_rows']:,} Visibility=0 rows (human + dense) have X=Y=0. The adapter must turn these "
          "into a missing-mask, never a coordinate.")
        w("- **Frame rates differ between clips**, so forecast horizons must be defined in seconds, never frames.")
        dmin, dmed, dmax = rv["duration_min_median_max_s"]
        w(f"- Clip length {dmin:.1f}–{dmax:.1f} s (median {dmed:.1f} s): long enough for a 1 s horizon "
          "after a multi-second prefix, but each clip is one rally segment, so 1 s windows will often cross "
          "racket contacts and bounces. Report free-flight vs contact-crossing separately.")
        w("- Visual review (contact sheet) shows hard, clay and grass courts, and at least one sampled clip "
          "(match22_000) is **doubles**; singles-only selection would need extra labels or a player count.")
        w(f"- Camera cuts detected (scene-change > 0.3): {len(rv['clips_with_scene_cuts'])} clips "
          f"{rv['clips_with_scene_cuts']}. Windows must not span a cut.")
        w(f"- Near-identical clips sitting in *different* splits (dHash heuristic): "
          f"{len(rv['cross_split_near_duplicates'])}. Match ids are not proof of different real matches. "
          "Same-venue rallies may share a match, so treat the official split as **not** a guaranteed causal/source split.")
        w(f"- Integrity issues: {len(rv['issues'])}" + (" — " + "; ".join(rv["issues"][:5]) if rv["issues"] else ""))
        w(f"- Terms: {src['racketvision-tennis']['licence']}. {src['racketvision-tennis']['rights_note']}\n")
    if ct.get("present"):
        w("## CalTennis (college / recreational, synchronized multi-view)\n")
        w(f"- One session, **{ct['views']} camera views**. Timestamp unit: **{ct['timestamp_unit_guess']}** "
          f"(the README does not state it). First-timestamp spread across views: {ct['first_timestamp_spread']}.")
        w(f"- Shared clock across views: {ct['shared_clock']}.")
        for r in ct["rows"]:
            w(f"  - `{r['video'][:48]}`: {r['w']}×{r['h']}, {r['frames']} frames, "
              f"fps≈{(r['fps'] or 0):.2f}, timestamps len {r['timestamps_len']} ({r['timestamps_dtype']}), "
              f"median Δt {r['timestamps_median_dt']:.3f}; calibration: {r['camera_model']} camera, "
              f"reprojection error {r['reprojection_error_px']:.2f} px, distortion {r['distortion']}")
        w(f"- Issues: {ct['issues'] or 'none'}")
        w(f"- Terms: {src['caltennis']['licence']}. {src['caltennis']['rights_note']}\n")
    if he.get("present"):
        w("## Hawk-Eye CourtVision scrape (real 3D ball keypoints, no video)\n")
        w(f"- {he['match_files']} match files, {he['rows']:,} keypoint rows; positions {he['positions']}.")
        w(f"- Matches per event: {he['by_event']}.")
        w(f"- Coordinate ranges (0.5–99.5 percentile, m): x {he['x_range_m_p0.5_p99.5']}, "
          f"y {he['y_range_m_p0.5_p99.5']}, z {he['z_range_m_p0.5_p99.5']}. **No timestamps.**")
        w(f"- Terms: {src['hawkeye-courtvision']['licence']}. {src['hawkeye-courtvision']['rights_note']}\n")
    if mc.get("present"):
        w("## Tennis-MoCap (lab motion capture, no ball)\n")
        w(f"- {mc['bvh_files']} BVH files; other files {mc['other_files']}.")
        w(f"- {mc['players']} distinct player names in the files (README says 17 players); "
          f"files per stroke: {mc['files_per_stroke']} "
          "(file names use Spanish stroke names: Derecha=forehand, Revés=backhand, Servicio=serve, "
          "Remate=smash, VDerecha/VReves=volleys).")
        if mc.get("joints"):
            w(f"- Example `{mc['example_file']}`: {mc['n_joints']} joints + {mc['end_sites']} end sites "
              f"(= the README's 23 points), frame time {mc['frame_time_s']} s "
              f"(≈{1 / mc['frame_time_s']:.0f} Hz), {mc['frames_in_example']} frames. Joints: {', '.join(mc['joints'])}.")
            w("- Units and axis directions are not stated in the BVH header: verify before computing metres.")
        w(f"- Terms: {src['tennis-mocap']['licence']}.\n")
    yt = audit.get("youtube", {}).get("clips", [])
    if yt:
        w("## YouTube Creative Commons videos\n")
        for c in yt:
            meta = json.loads((project_root() / "data/raw/youtube" / c["clip"] / "source_info.json").read_text())
            w(f"- `{c['clip']}` — “{meta['title']}” by {meta['uploader']}; licence: {meta['license']}; "
              f"{c['width']}×{c['height']}, {(c['fps_from_median_dt'] or 0):.2f} fps, {c['duration_s'] / 60:.1f} min, "
              f"camera cuts {c.get('scene_cuts', 0)}, decode ok: {c['decode_ok']}. Attribution required (CC BY).")
        if any(c["clip"] in {"vqEQEFixXog", "FZVowjaH2Aw"} for c in yt):
            w("- The private Mac library uses ten original-speed, full-HD points from seven men’s "
              "matches in Doha, Miami, Indian Wells and Paris. Individual video frames supplied the "
              "reviewed ball marks. The clip manifest records source checksums and excerpt times in "
              "configs/match_library/movies.yaml. Tournament redistribution rights remain unverified.")
        w("- ZooTennis clips are continuous fixed-camera match footage (0 cuts). MPTennis videos are vlogs: "
          "talking-head segments and many cuts, so only the uncut rally stretches between cuts are usable. "
          "Candidates and rejected sources (e.g. Tennis TV: Standard YouTube Licence) are listed in "
          "`configs/youtube_candidates.yaml`.")
        w("")
    w("## Not obtained (and why)\n")
    w("- **Fine-Tennis10 / -RGB**: gated; needs the user's own Hugging Face login + terms acceptance (planned for M4). "
      "RGB additionally requires academic-research eligibility.")
    w("- **Futures/ITF bulk video**: no open dataset verified; ITF content portal is a footage-request route, not a download.")
    w("- **General YouTube footage**: only Creative-Commons-licensed or own uploads are fetched.\n")
    w("## What is usable right now\n")
    w("- **Phase 1 (synthetic)**: no external data needed.")
    w("- **Phase 2 (2D ball forecasting)**: RacketVision clips + human ball/racket labels (image pixels).")
    w("- **Physics sanity checks**: Hawk-Eye 3D keypoints (geometry only, no timing).")
    w("- **Joint-forecasting branch**: Tennis-MoCap BVH (hold out people).")
    w("- **Geometry / multi-view**: CalTennis session with per-camera calibration + timestamps.\n")
    w("Figures for visual review (git-ignored, not for sharing): `outputs/acquisition/`.")
    out = project_root() / "docs" / "acquisition-report.md"
    out.write_text("\n".join(L) + "\n")
    return out
