# Score raw Studio playback timing, onscreen player paths, and independently reviewed feet.
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import yaml


def gaps(values, quantile):
    values = np.array(values)
    intervals = np.diff(values)
    intervals = intervals[intervals > 0]
    return float(np.quantile(intervals, quantile) * 1000) if len(intervals) else None


def painted_pairs(drawn, stamps, refs, reviewed_cuts, raw):
    """Apply the frozen same-track pair rule to source-synchronous circle commits."""
    from bisect import bisect_right

    from rogernet.evaluation.ball_tracking import TIME_EPS, match_observations

    fresh = {
        i: draw["ball"]
        for i, draw in sorted(drawn.items())
        if draw.get("ball") is not None and abs(draw["ball"]["t"] - stamps[i]) <= TIME_EPS
    }
    # The renderer does not export identities. Read the same frozen scanner's track starts
    # and its five-second restarts for the continuity rule, after the live run has ended.
    chunk_starts = {}
    for mark in raw["observations"]:
        chunk_starts.setdefault(int(mark["t"] / raw["chunkSeconds"]), mark["t"])
    resets = [*raw["cuts"], *raw["trackStarts"], *chunk_starts.values()]
    judged = match_observations(
        refs, list(fresh.values()), reviewed_cuts, resets, raw["width"], raw["height"]
    )
    eligible = hits = no_missing_frame = 0
    previous = 0
    for row in judged:
        if row["policy"] != "exact_frame":
            continue
        index = bisect_right(stamps, row["review_t"] + TIME_EPS) - 1
        eligible += int(row["eligible_pair"])
        if row["hit_pair"]:
            hits += 1
            no_missing_frame += int(all(i in fresh for i in range(previous, index + 1)))
        previous = index
    return {
        "eligible_pairs": eligible,
        "hit_pairs": hits,
        "hit_pairs_without_empty_frame": no_missing_frame,
    }


def score_paints(trace, movie, annotations, frames, detector_path, reviewed_cuts):
    """Match real drawing commands to source-frame intervals and independent AV-output samples."""
    from bisect import bisect_right

    from rogernet.match_view.library import observations
    from rogernet.video.probe import frame_times

    stamps = frame_times(movie)
    refs = observations(annotations, stamps, int(trace["width"]), int(trace["height"]))
    scale = np.array([trace["width"], trace["height"]])
    paints = sorted(
        (
            o
            for o in trace["paints"]
            if trace["playHost"] <= o["host"] <= trace["stopHost"] and o.get("media") is not None
        ),
        key=lambda o: o["host"],
    )
    if not paints or trace["predictedPoseLead"] != 3:
        raise ValueError("No Canvas events from the requested three-second figure configuration")
    separate = trace.get("dedicatedBallPaints")
    ball_paints = (
        paints
        if separate is None
        else sorted(
            (
                p
                for p in separate
                if trace["playHost"] <= p["host"] <= trace["stopHost"]
                and p.get("media") is not None
            ),
            key=lambda p: p["host"],
        )
    )
    # Source PTS are decoded separately from the file. The last draw within a source frame's
    # presentation interval determines what the Canvas supplied by the end of that interval.
    drawn = {}
    centers = {}
    for draw in ball_paints:
        # The dedicated movie layer supplies AVFoundation's PTS for its selected video buffer.
        # Old Canvas traces supply only the player time read inside the draw callback.
        coordinate_time = draw.get("displayedPTS", draw["media"])
        ix = bisect_right(stamps, coordinate_time + 1e-6) - 1
        if 0 <= ix < len(stamps):
            drawn[ix] = draw
        if ball := draw.get("ball"):
            idx = bisect_right(stamps, ball["t"] + 1e-6) - 1
            if idx < 0 or abs(stamps[idx] - ball["t"]) > 1e-6:
                raise ValueError("A painted ball center does not correspond to a source frame")
            centers.setdefault(idx, []).append(draw)
    pixels = lambda o, r: float(
        np.linalg.norm((np.array([o["x"], o["y"]]) - np.array([r["x"], r["y"]])) * scale)
    )
    by_index = {bisect_right(stamps, f["pts"] + 1e-6) - 1 for f in frames}
    samples_at = {bisect_right(stamps, f["pts"] + 1e-6) - 1: i for i, f in enumerate(frames)}
    physical = sorted(ball_paints, key=lambda q: q.get("intendedHost") or q["host"])
    physical_hosts = [q.get("intendedHost") or q["host"] for q in physical]
    painted_indices = sorted(drawn)
    totals = {
        "visible": 0,
        "host_end_eligible": 0,
        "host_mid_hits15": 0,
        "host_mid_exact_source_hits15": 0,
        "host_end_hits15": 0,
        "host_end_exact_source_hits15": 0,
        "unreadable": 0,
        "unreadable_frames_with_circle": 0,
        "visible_without_sampled_video": 0,
        "visible_with_canvas_draw": 0,
        "visible_without_redraw": 0,
        "visible_with_fresh_circle": 0,
        "visible_stale_circle": 0,
        "visible_missing_circle": 0,
        "fresh_hits_15px": 0,
        "fresh_hits_22px": 0,
        "visible_any_paint_for_reference_source": 0,
        "any_paint_source_hits15": 0,
        "offline_hits15": 0,
        "live_source_and_offline": 0,
        "live_source_equal_offline": 0,
        "at_frame_end_hits15_including_stale": 0,
        "at_frame_end_hits22_including_stale": 0,
        "visible_without_redraw_with_previous_circle": 0,
    }
    offline = {}
    if detector_path:
        raw = json.loads(detector_path.read_text())
        if (
            raw["movieFile"] != movie.name
            or raw["movieSHA256"] != hashlib.sha256(movie.read_bytes()).hexdigest()
        ):
            raise ValueError("The frozen detector file and the raw movie differ")
        offline = {round(r["t"], 6): r for r in raw["observations"]}
        totals.update(painted_pairs(drawn, stamps, refs, reviewed_cuts, raw))
    refs_info = []
    for ref in refs:
        t = ref["t"]
        index = bisect_right(stamps, t + 1e-6) - 1
        current = drawn.get(index)
        j = bisect_right(painted_indices, index) - 1
        screen = drawn[painted_indices[j]] if j >= 0 else None
        ball = screen.get("ball") if screen else None
        if ref.get("x") is None:
            totals["unreadable"] += 1
            totals["unreadable_frames_with_circle"] += int(ball is not None)
            continue
        totals["visible"] += 1
        # Separately sample the latest scheduled paint on the host clock immediately
        # before the next independently decoded source frame. A skipped following
        # buffer has no exact interval endpoint and is excluded from this cross-check.
        sample_i = samples_at.get(index)
        if (
            sample_i is not None
            and sample_i + 1 < len(frames)
            and samples_at.get(index + 1) == sample_i + 1
        ):
            totals["host_end_eligible"] += 1
            start = frames[sample_i]["host"]
            end = frames[sample_i + 1]["host"]
            for position, instant in (("mid", (start + end) / 2), ("end", end - 1e-7)):
                pi = bisect_right(physical_hosts, instant) - 1
                tip = physical[pi].get("ball") if pi >= 0 else None
                if tip and pixels(tip, ref) <= 15:
                    totals[f"host_{position}_hits15"] += 1
                    totals[f"host_{position}_exact_source_hits15"] += int(abs(tip["t"] - t) <= 1e-6)

        totals["visible_without_sampled_video"] += int(index not in by_index)
        totals["visible_with_canvas_draw"] += int(current is not None)
        totals["visible_without_redraw"] += int(current is None)
        fresh = ball is not None and abs(ball["t"] - t) <= 1e-6
        totals["visible_with_fresh_circle"] += int(fresh)
        totals["visible_stale_circle"] += int(ball is not None and not fresh)
        totals["visible_missing_circle"] += int(ball is None)
        totals["visible_without_redraw_with_previous_circle"] += int(
            current is None and ball is not None
        )
        err = pixels(ball, ref) if ball else None
        for key, threshold in [("15", 15), ("22", np.linalg.norm(scale) * 0.01)]:
            hit = err is not None and err <= threshold
            totals[f"fresh_hits_{key}px"] += int(fresh and hit)
            totals[f"at_frame_end_hits{key}_including_stale"] += int(hit)
        ever = centers.get(index)
        totals["visible_any_paint_for_reference_source"] += int(bool(ever))
        if ever:
            totals["any_paint_source_hits15"] += int(pixels(ever[-1]["ball"], ref) <= 15)
        detected = offline.get(round(t, 6))
        if detected:
            totals["offline_hits15"] += int(pixels(detected, ref) <= 15)
            if ever:
                totals["live_source_and_offline"] += 1
                totals["live_source_equal_offline"] += int(
                    pixels(ever[-1]["ball"], detected) < 1e-4
                )
        refs_info.append(
            {
                "target": t,
                "fresh": fresh,
                "new_draw": current is not None,
                "error_px": err,
                "painted_source": ball["t"] if ball else None,
                "sampled_video": index in by_index,
            }
        )
    # Use the latest actual drawing command at a frame's host timestamp. A decoded buffer
    # sampled between draws retains the preceding Canvas state, including its empty states.
    hosts = [p["host"] for p in paints]
    evidence = trace.get("poseEvidence")
    evidence_times = [row["t"] for row in evidence or []]
    pose_cuts = sorted(trace.get("poseCuts") or [])
    layer_paints = trace.get("nativePosePaints")
    native_frames = {round(p["displayedPTS"], 6): p for p in layer_paints or []}
    geometry_errors = [
        p[side]["maxGeometryErrorPx"]
        for p in layer_paints or []
        for side in ("near", "far")
        if p.get(side)
    ]
    sampled = {
        "frames": len(frames),
        "window_unoccluded_frames": 0,
        "three_second_ball_trail": 0,
        "both_figures_and_ball_trail": 0,
        "near": 0,
        "far": 0,
        "both": 0,
        "both_issued_within_350ms": 0,
        "both_issued_after_decoded_frame": 0,
    }
    tracked_readiness = any("nearPoseIssue" in f or "farPoseIssue" in f for f in frames)
    if tracked_readiness:
        sampled.update(
            dict.fromkeys(
                [
                    "exact_pair_ready_at_decoded_pts",
                    "exact_pair_and_ball_ready_at_decoded_pts",
                    "future_pose_from_renderer_lookup",
                ],
                0,
            )
        )
    if evidence is not None:
        sampled.update(
            dict.fromkeys(
                [
                    "no_recent_pose_sample",
                    "recent_sample_missing_one_or_both_poses",
                    "recent_sample_missing_near_only",
                    "recent_sample_missing_far_only",
                    "recent_sample_missing_both",
                    "both_poses_observed_but_model_withheld",
                    "both_forecasts_possible",
                    "both_possible_and_painted",
                    "both_possible_and_painted_from_exact_sample",
                    "both_painted_when_exact_pair_unavailable",
                ],
                0,
            )
        )
        # Recheck all rendered joint coordinates against independent native inference for
        # the same source PTS. A figure can be drawn many times between model updates.
        if any(p.get("nearPoseFingerprint") or p.get("farPoseFingerprint") for p in paints):
            replay = {round(row["t"], 6): row for row in evidence}
            sampled["checked_joint_paints"] = 0
            sampled["joint_paints_equal_prefix_replay"] = 0
            for draw in paints:
                for side in ("near", "far"):
                    fingerprint = draw.get(side + "PoseFingerprint")
                    if not fingerprint:
                        continue
                    expected = replay.get(round(draw[side + "Target"] - 3, 6), {})
                    sampled["checked_joint_paints"] += 1
                    sampled["joint_paints_equal_prefix_replay"] += int(
                        expected.get(side + "PoseFingerprint") == fingerprint
                    )
        if layer_paints is not None:
            replay = {round(row["t"], 6): row for row in evidence}
            checked = equal = 0
            for p in layer_paints:
                if p.get("issue") is None:
                    continue
                if p["issue"] > p["displayedPTS"] + 1e-6:
                    raise ValueError("A future pose was committed before its source frame")
                source = replay.get(round(p["issue"], 6), {})
                for side in ("near", "far"):
                    if record := p.get(side):
                        checked += 1
                        equal += int(record["fingerprint"] == source.get(side + "PoseFingerprint"))
            sampled["checked_joint_paints"] = checked
            sampled["joint_paints_equal_prefix_replay"] = equal
    for f in frames:
        sampled["window_unoccluded_frames"] += int(f.get("unoccluded", False))
        i = bisect_right(hosts, f["host"]) - 1
        draw = paints[i] if i >= 0 else {}
        n = draw.get("nearTarget")
        far = draw.get("farTarget")
        if layer_paints is not None:
            layer_paint = native_frames.get(round(f["pts"], 6), {})
            n, far = [
                layer_paint["issue"] + 3 if (layer_paint.get(side) or {}).get("segments", 0) else None
                for side in ("near", "far")
            ]
        if evidence is not None:
            pts = f["pts"]
            ix = bisect_right(evidence_times, pts + 1e-7) - 1
            cut_ix = bisect_right(pose_cuts, pts + 1e-7) - 1
            start = pose_cuts[cut_ix] if cut_ix >= 0 else 0
            row = evidence[ix] if ix >= 0 else None
            both_drawn = n is not None and far is not None
            possible = False
            if row is None or pts - row["t"] > 0.22 or row["t"] < start:
                sampled["no_recent_pose_sample"] += 1
            elif not (row["observedNear"] and row["observedFar"]):
                sampled["recent_sample_missing_one_or_both_poses"] += 1
                if row["observedNear"]:
                    sampled["recent_sample_missing_far_only"] += 1
                elif row["observedFar"]:
                    sampled["recent_sample_missing_near_only"] += 1
                else:
                    sampled["recent_sample_missing_both"] += 1
            elif not (row["forecastNear"] and row["forecastFar"]):
                sampled["both_poses_observed_but_model_withheld"] += 1
            else:
                possible = True
                sampled["both_forecasts_possible"] += 1
                sampled["both_possible_and_painted"] += int(both_drawn)
                sampled["both_possible_and_painted_from_exact_sample"] += int(
                    both_drawn and abs(max(n, far) - 3 - row["t"]) < 1e-6
                )
            sampled["both_painted_when_exact_pair_unavailable"] += int(both_drawn and not possible)
            if tracked_readiness:
                # The probe asked the renderer's normal lookup at this decoded source PTS.
                # Requiring the same source and a real limb in the post-run replay keeps the
                # count distinct from an older visible Canvas image or a model future.
                n_issue, f_issue = f.get("nearPoseIssue"), f.get("farPoseIssue")
                aligned = (
                    possible
                    and n_issue is not None
                    and f_issue is not None
                    and abs(n_issue - row["t"]) < 1e-6
                    and abs(f_issue - row["t"]) < 1e-6
                )
                sampled["exact_pair_ready_at_decoded_pts"] += int(aligned)
                sampled["exact_pair_and_ball_ready_at_decoded_pts"] += int(aligned and f["ball"])
                sampled["future_pose_from_renderer_lookup"] += int(
                    any(t is not None and t > pts + 1e-6 for t in (n_issue, f_issue))
                )
        sampled["near"] += int(n is not None)
        sampled["far"] += int(far is not None)
        sampled["both"] += int(n is not None and far is not None)
        long_ball = draw.get("longBallIssue") is not None and draw.get("longBallKnots", 0) >= 2
        sampled["three_second_ball_trail"] += int(long_ball)
        sampled["both_figures_and_ball_trail"] += int(
            long_ball and n is not None and far is not None
        )
        if n is not None and far is not None:
            age = f["pts"] - (max(n, far) - 3)
            sampled["both_issued_within_350ms"] += int(-1e-6 <= age <= 0.35)
            sampled["both_issued_after_decoded_frame"] += int(age < -1e-6)
    detail = {
        "visible_marks": totals,
        "figures_on_sampled_frames": sampled,
        "paints": len(paints),
        "paints_with_three_second_ball_trail": sum(
            p.get("longBallKnots", 0) >= 2 and p.get("longBallIssue") is not None for p in paints
        ),
        "requested_ball_lead": trace.get("requestedBallLead"),
        "paints_with_both_poses": sum(
            p.get("nearTarget") is not None and p.get("farTarget") is not None for p in paints
        ),
        "paints_with_ball_circle": sum(p.get("ball") is not None for p in ball_paints),
        "ball_paints": len(ball_paints),
        "source_frames": len(stamps),
        "source_intervals_with_ball_draw": len(drawn),
        "ball_review": refs_info,
    }
    if layer_paints is not None:
        detail["native_pose_layer"] = {
            "commits": len(layer_paints),
            "source_intervals": len(native_frames),
            "display_link_commits": sum(p["fromDisplayLink"] for p in layer_paints),
            "independent_buffer_commits_while_occluded": sum(
                not p["fromDisplayLink"] for p in layer_paints
            ),
            "max_projected_limb_or_dot_error_source_px": max(geometry_errors, default=None),
        }
    return detail


def score(trace, movie, anchors, reviewed_cuts, ball_annotations=None, detector_path=None):
    rows = trace["samples"]
    rules = json.loads(anchors.read_text())
    with movie.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != rules["videoSHA256"]:
            raise ValueError(f"Reviewed timestamps do not belong to {movie}")
    if not rows or not trace["rawBall"] or not trace["rawPlayers"]:
        raise ValueError("No qualifying raw playback trace")
    frames = sorted(
        {r["pts"]: r for r in rows if r.get("pts") is not None}.values(), key=lambda r: r["pts"]
    )
    if len(frames) < 2:
        raise ValueError("Need multiple independently decoded frames")
    elapsed = trace["stopHost"] - trace["playHost"]
    points = np.array([r["pts"] for r in frames])
    duration = trace["duration"]
    # Each distinct decoded buffer represents the interval until the next buffer.
    # Count a large frame gap separately instead of filling it as a stream of frames.
    durations = np.minimum(np.diff(points, append=duration), 2 / trace["fps"]).clip(0)
    scale = np.array([trace["width"], trace["height"]])
    inside = [r for r in trace["canvas"] if trace["playHost"] <= r["host"] <= trace["stopHost"]]
    cuts = np.array(trace["cuts"])
    boundaries = np.unique(np.r_[cuts, np.array(reviewed_cuts)])
    real_anchors = rules["observations"]
    result = {
        "movie": movie.name,
        "fps": trace["fps"],
        "movie_seconds": duration,
        "wall_seconds": elapsed,
        "seconds_to_ready_and_play": trace["loadSeconds"],
        "decoded_frames": len(frames),
        "decoded_fps": len(frames) / elapsed,
        "playhead_advance": points[-1] - points[0],
        "last_pts": points[-1],
        "median_buffer_gap_ms": gaps([r["host"] for r in frames], 0.5),
        "p95_buffer_gap_ms": gaps([r["host"] for r in frames], 0.95),
        "longest_buffer_gap_ms": gaps([r["host"] for r in frames], 1),
        "main_thread_samples": len(rows),
        "main_thread_p95_gap_ms": gaps([r["host"] for r in rows], 0.95),
        "canvas_draws": len(inside),
        "canvas_hz": len(inside) / elapsed,
        "canvas_p95_gap_ms": gaps([r["host"] for r in inside], 0.95),
        "display_callbacks": len(trace["displayHosts"]),
        "display_hz": len(trace["displayHosts"]) / elapsed,
        "window_unoccluded": trace["windowWasUnoccluded"],
        "detected_cut_times": cuts.tolist(),
        "reviewed_cut_times": reviewed_cuts,
        "scanner_error": trace.get("scannerError"),
        "both_seconds": float(
            durations[[bool(r["near"].get("tip") and r["far"].get("tip")) for r in frames]].sum()
        ),
        "sampled_frame_seconds": float(durations.sum()),
        "three_second_ball_path_seconds": float(durations[[r["ball"] for r in frames]].sum()),
    }
    if trace.get("predictedPoseLead") == 3:
        result["live_overlays"] = score_paints(
            trace, movie, ball_annotations, frames, detector_path, reviewed_cuts
        )
    for side in ("near", "far"):
        available = np.array([r[side].get("tip") is not None for r in frames])
        state = np.flatnonzero(np.diff(np.r_[False, ~available, False]))
        missing = [
            (float(points[a]), float(points[b]) if b < len(points) else duration)
            for a, b in state.reshape(-1, 2)
        ]
        scoring = []
        scoring_times = []
        eligible = 0
        forecasts = []
        forecast_times = []
        hold_errors = []
        common_forecasts = []
        forecast_eligible = 0
        for observed in real_anchors:
            if side not in observed:
                continue
            t = observed["t"]
            target = np.array([observed[side]["x"], observed[side]["y"]])
            for lead in (0, 3):
                if t < lead:
                    continue
                if lead and any(t - lead < boundary <= t for boundary in reviewed_cuts):
                    continue
                if lead:
                    forecast_eligible += 1
                else:
                    eligible += 1
                i = int(np.abs(points - (t - lead)).argmin())
                row = frames[i]
                if abs(row["pts"] - (t - lead)) > 0.055:
                    continue
                point = row[side].get("tip" if lead else "anchor")
                if point is not None:
                    (forecasts if lead else scoring).append(
                        float(np.linalg.norm((np.array(point) - target) * scale))
                    )
                    (forecast_times if lead else scoring_times).append(t)
                    if lead and row[side].get("anchor") is not None:
                        hold_errors.append(
                            float(np.linalg.norm((np.array(row[side]["anchor"]) - target) * scale))
                        )
                        common_forecasts.append(forecasts[-1])
        jumps = []
        across_cut = []
        large = []
        tip_jumps = []
        prev = None
        previous_cutoff = None
        updates = 0
        for row in frames:
            if row["cutoff"] != previous_cutoff:
                if row[side].get("tip"):
                    updates += 1
                previous_cutoff = row["cutoff"]
            if (
                prev is not None
                and row["cutoff"] != prev["cutoff"]
                and 0 < row["pts"] - prev["pts"] <= 0.25
            ):
                same_shot = not np.any(
                    (boundaries > prev["cutoff"]) & (boundaries <= row["cutoff"])
                )
                for key, all_jumps in (("anchor", jumps), ("tip", tip_jumps)):
                    a = row[side].get(key)
                    b = prev[side].get(key)
                    if a is None or b is None:
                        continue
                    dist = float(np.linalg.norm((np.array(a) - b) * scale))
                    if same_shot:
                        all_jumps.append(dist)
                        if key == "anchor" and dist > 0.10 * trace["width"]:
                            large.append([row["pts"], dist])
                    elif key == "anchor":
                        across_cut.append(dist)
            prev = row
        result[side] = {
            "trail_seconds": float(durations[available].sum()),
            "first_trail_pts": float(points[available][0]) if available.any() else None,
            "trail_cutoffs": updates,
            "draw_calls_with_trail": sum(r[side].get("tip") is not None for r in inside),
            "draw_calls_without_current_foot": sum(
                r[side].get("tip") is not None and r[side].get("anchor") is None for r in inside
            ),
            "drawn_anchor_or_tip_changes": sum(
                r[side].get("tip") is not None and r[side] != p[side] for p, r in pairwise(inside)
            ),
            "gaps_gt_0.4s": sum(b - a > 0.4 for a, b in missing),
            "longest_absence_s": max((b - a for a, b in missing), default=0),
            "same_shot_anchor_changes": len(jumps),
            "p95_anchor_change_px": float(np.quantile(jumps, 0.95)) if jumps else None,
            "max_anchor_change_px": max(jumps, default=None),
            "large_same_shot_anchor_changes": large,
            "max_tip_change_px": max(tip_jumps, default=None),
            "p95_tip_change_px": float(np.quantile(tip_jumps, 0.95)) if tip_jumps else None,
            "across_cut_anchor_changes": len(across_cut),
            "eligible_visible_reviewed_feet": eligible,
            "reviewed_foot_errors_px": scoring,
            "reviewed_foot_target_s": scoring_times,
            "reviewed_disagreements_over_5pct_width": sum(
                error > 0.05 * trace["width"] for error in scoring
            ),
            "eligible_three_second_reviewed_feet": forecast_eligible,
            "three_second_foot_errors_px": forecasts,
            "three_second_foot_target_s": forecast_times,
            "forecast_at_common_hold_targets_px": common_forecasts,
            "hold_at_common_targets_px": hold_errors,
        }
    return result


def aggregate(items):
    seconds = sum(r["sampled_frame_seconds"] for r in items)
    wall = sum(r["wall_seconds"] for r in items)
    result = {
        "clips": len(items),
        "elapsed_seconds": wall,
        "sampled_frame_seconds": seconds,
        "canvas_draws": sum(r["canvas_draws"] for r in items),
        "display_callbacks": sum(r["display_callbacks"] for r in items),
        "unoccluded_windows": sum(r["window_unoccluded"] for r in items),
        "both_player_pct": 100 * sum(r["both_seconds"] for r in items) / seconds,
        "three_second_ball_path_pct": 100
        * sum(r["three_second_ball_path_seconds"] for r in items)
        / seconds,
        "real_time_factor": sum(r["playhead_advance"] for r in items) / wall,
        "scanner_errors": [r["scanner_error"] for r in items if r["scanner_error"]],
    }
    if all("live_overlays" in item for item in items):
        live = [item["live_overlays"] for item in items]
        totals = {
            key: sum(part[key] for part in live)
            for key in [
                "paints",
                "paints_with_both_poses",
                "paints_with_ball_circle",
                "ball_paints",
                "source_frames",
                "source_intervals_with_ball_draw",
            ]
        }
        for field in ["visible_marks", "figures_on_sampled_frames"]:
            totals[field] = {key: sum(part[field][key] for part in live) for key in live[0][field]}
        result["live_overlays"] = totals
    result["by_source_fps"] = {}
    for rate in sorted({round(clip["fps"]) for clip in items}):
        subset = [clip for clip in items if round(clip["fps"]) == rate]
        elapsed = sum(clip["wall_seconds"] for clip in subset)
        result["by_source_fps"][str(rate)] = {
            "clips": len(subset),
            "sampled_distinct_video_fps": sum(clip["decoded_frames"] for clip in subset) / elapsed,
            "player_canvas_draws_per_second": sum(clip["canvas_draws"] for clip in subset)
            / elapsed,
            "display_callbacks_per_second": sum(clip["display_callbacks"] for clip in subset)
            / elapsed,
            "worst_clip_p95_main_thread_gap_ms": max(
                clip["main_thread_p95_gap_ms"] for clip in subset
            ),
        }
        if all("live_overlays" in r for r in subset):
            detail = [r["live_overlays"] for r in subset]
            target = result["by_source_fps"][str(rate)]
            target["visible_ball_marks"] = sum(d["visible_marks"]["visible"] for d in detail)
            target["fresh_ball_hits15"] = sum(d["visible_marks"]["fresh_hits_15px"] for d in detail)
            target["frame_end_ball_hits15"] = sum(
                d["visible_marks"]["at_frame_end_hits15_including_stale"] for d in detail
            )
            target["no_ball_redraw_on_visible_mark"] = sum(
                d["visible_marks"]["visible_without_redraw"] for d in detail
            )
            target["source_frames"] = sum(d["source_frames"] for d in detail)
            target["source_intervals_with_ball_draw"] = sum(
                d["source_intervals_with_ball_draw"] for d in detail
            )
            target["decoded_with_both_figures"] = sum(
                d["figures_on_sampled_frames"]["both"] for d in detail
            )
            target["decoded"] = sum(d["figures_on_sampled_frames"]["frames"] for d in detail)
    for side in ("near", "far"):
        vals = [r[side] for r in items]
        errors = [v for d in vals for v in d["reviewed_foot_errors_px"]]
        future = [v for d in vals for v in d["three_second_foot_errors_px"]]
        held = [v for d in vals for v in d["hold_at_common_targets_px"]]
        matched = [v for d in vals for v in d["forecast_at_common_hold_targets_px"]]
        result[side] = {
            "present_pct": 100 * sum(v["trail_seconds"] for v in vals) / seconds,
            "cutoffs_with_trail_per_elapsed_second": sum(v["trail_cutoffs"] for v in vals) / wall,
            "canvas_draws_with_trail": sum(v["draw_calls_with_trail"] for v in vals),
            "draw_calls_without_current_foot": sum(
                v["draw_calls_without_current_foot"] for v in vals
            ),
            "drawn_anchor_or_tip_changes": sum(v["drawn_anchor_or_tip_changes"] for v in vals),
            "gaps_gt_0.4s": sum(v["gaps_gt_0.4s"] for v in vals),
            "longest_absence_s": max(v["longest_absence_s"] for v in vals),
            "large_anchor_changes": sum(len(v["large_same_shot_anchor_changes"]) for v in vals),
            "max_anchor_change_px": max(
                (v["max_anchor_change_px"] for v in vals if v["max_anchor_change_px"] is not None),
                default=None,
            ),
            "reviewed_scored": len(errors),
            "reviewed_disagreements_over_5pct_width": sum(
                v["reviewed_disagreements_over_5pct_width"] for v in vals
            ),
            "reviewed_eligible": sum(v["eligible_visible_reviewed_feet"] for v in vals),
            "reviewed_mean_error_px": float(np.mean(errors)) if errors else None,
            "reviewed_median_error_px": float(np.median(errors)) if errors else None,
            "reviewed_p95_error_px": float(np.quantile(errors, 0.95)) if errors else None,
            "three_second_scored": len(future),
            "three_second_eligible": sum(v["eligible_three_second_reviewed_feet"] for v in vals),
            "three_second_mean_error_px": float(np.mean(future)) if future else None,
            "common_hold_targets": len(held),
            "three_second_forecast_at_common_hold_targets_px": float(np.mean(matched))
            if matched
            else None,
            "hold_at_common_targets_px": float(np.mean(held)) if held else None,
        }
    return result


def compare(before, after):
    """Separate changes in error on a common reviewed frame from changes in coverage."""
    if {r["movie"] for r in before} != {r["movie"] for r in after}:
        raise ValueError("A paired comparison requires the same movies.")

    def by_mark(items, side, field):
        return {
            (clip["movie"], t): error
            for clip in items
            for t, error in zip(
                clip[side][field + "_target_s"], clip[side][field + "_errors_px"], strict=True
            )
        }

    comparison = {}
    for side in ("near", "far"):
        rows = {}
        for field in ("reviewed_foot", "three_second_foot"):
            a = by_mark(before, side, field)
            b = by_mark(after, side, field)
            common = sorted(a.keys() & b.keys())
            rows[field] = {
                "paired_targets": len(common),
                "before_only": len(a.keys() - b.keys()),
                "after_only": len(b.keys() - a.keys()),
                "before_mean_px": float(np.mean([a[k] for k in common])) if common else None,
                "after_mean_px": float(np.mean([b[k] for k in common])) if common else None,
            }
        comparison[side] = rows
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("movie_folder", type=Path)
    parser.add_argument("reviewed", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=["all", "development", "heldout"], default="all")
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Also score the shared reviewed times against this previous report.",
    )
    parser.add_argument(
        "--detector-traces",
        type=Path,
        help="Frozen offscreen movie-only detections for comparison with circles actually painted",
    )
    args = parser.parse_args()
    catalogue = yaml.safe_load((args.reviewed / "movies.yaml").read_text())
    development = {"FZVowjaH2Aw", "vqEQEFixXog"}
    reports = [
        score(
            json.loads(p.read_text()),
            args.movie_folder / (p.stem + ".mp4"),
            args.reviewed / (p.stem + ".player-anchors.json"),
            catalogue[p.stem].get("cuts_s", []),
            args.reviewed / (p.stem + ".csv"),
            args.detector_traces / (p.stem + ".detections.json") if args.detector_traces else None,
        )
        for p in sorted(args.traces.glob("*.json"))
        if args.split == "all" or (p.stem in development) == (args.split == "development")
    ]
    result = {"summary": aggregate(reports), "clips": reports}
    if args.baseline:
        result["paired_review"] = compare(json.loads(args.baseline.read_text())["clips"], reports)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2))
