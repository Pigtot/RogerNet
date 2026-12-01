# Score the continuously updated two-second path against held-out human ball marks.
from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from rogernet.config import outputs_root
from rogernet.data.racketvision import RacketVisionRelease, cut_frames
from rogernet.evaluation.metrics import cluster_bootstrap_mean
from rogernet.match_view.session import MatchSession
from rogernet.match_view.short_horizon import load_short_horizon
from rogernet.match_view.source import frames
from rogernet.match_view.trajectory import load_trajectories

HORIZONS = np.array([0.5, 1.0, 1.5, 2.0])
STRIDE_S = 0.4
TOLERANCE_S = 0.06


def _score_clip(clip, stream):
    """Select cutoffs by visibility and time. Read future labels only after the forecast."""
    stops = np.unique(np.r_[cut_frames(clip.times_s, clip.cuts_s), len(clip.times_s)])
    visible = np.isfinite(clip.label_xy).all(axis=1)
    indices, truth = clip.label_frames[visible], clip.label_xy[visible]
    last_cutoff = -np.inf
    for moment in stream:
        frame = moment.frame
        now = frame.time_s
        if frame.reset:
            last_cutoff = -np.inf
        if frame.ball_xy is None or now - last_cutoff < STRIDE_S - 1e-6:
            continue
        last_cutoff = now
        stop = stops[np.searchsorted(stops, frame.index, side="right")]
        same_scene = (indices > frame.index) & (indices < stop)
        times = clip.times_s[indices[same_scene]]
        points = truth[same_scene]
        complete = now + HORIZONS <= clip.times_s[stop - 1] + 1e-6
        offsets = np.full(len(HORIZONS), np.nan)
        errors = np.full((len(HORIZONS), 2), np.nan)
        path = moment.trajectory
        for j, lead in enumerate(HORIZONS):
            if not complete[j] or not len(times):
                continue
            idx = int(np.argmin(np.abs(times - (now + lead))))
            offset = times[idx] - (now + lead)
            if abs(offset) > TOLERANCE_S + 1e-6:
                continue
            offsets[j] = offset
            if path is not None:
                # Compare the nominal lead against the same nearby label for both methods,
                # as in the M2 sparse-label benchmark. All four leads are on the path grid.
                pred = path.xy[np.flatnonzero(np.isclose(path.lead_s, lead)).item()]
                errors[j, 0] = np.linalg.norm(pred * [clip.width, clip.height] - points[idx])
                errors[j, 1] = np.linalg.norm(frame.ball_xy - points[idx])
        yield complete, path is not None, offsets, errors


def _readout(groups, complete, offsets, errors):
    metrics = []
    for j, lead in enumerate(HORIZONS):
        matched = np.isfinite(errors[:, j, 0])
        paired = errors[matched, j]
        n = int(matched.sum())
        label_matches = np.isfinite(offsets[:, j])
        group = groups[matched]
        n_matches = len(np.unique(group))
        means = paired.mean(axis=0) if n else (None, None)
        delta = paired[:, 0] - paired[:, 1]
        interval = cluster_bootstrap_mean(delta, group)[1:] if n_matches > 1 else None
        metrics.append(
            {
                "horizon_s": float(lead),
                "cutoffs_with_complete_horizon": int(complete[:, j].sum()),
                "cutoffs_with_visible_target": int(label_matches.sum()),
                "forecasts_scored": n,
                "matches_scored": n_matches,
                "mean_trajectory_error_px": means[0],
                "mean_last_position_error_px": means[1],
                "paired_difference_95pct_ci_px": interval,
                "max_abs_target_time_offset_s": float(np.abs(offsets[matched, j]).max())
                if n
                else None,
            }
        )
    return metrics


def evaluate() -> Path:
    """Run the actual playback estimator on all held-out clips and save the paired metrics."""
    start = monotonic()
    release = RacketVisionRelease.open()
    test = release.groups["test"]
    model = load_trajectories("", release)
    short_model = load_short_horizon()
    model_matches = {str(clip).rpartition("_")[0] for clip in model.clips}
    if model_matches & {match for match, _ in test}:
        raise ValueError("The trajectory library contains a held-out test match")
    rows = []
    groups = []
    for match, rally in test:
        clip = release.clip(match, rally)
        session = MatchSession(clip.width, clip.height, 0, short_model, trajectory_model=model)
        with closing(frames(clip)) as video:
            # The path uses ball pixels and marks, so this replay can omit player inference.
            batch = list(_score_clip(clip, (session.advance(f, []) for f in video)))
        rows.extend(batch)
        groups.extend([match] * len(batch))
    if not rows:
        raise ValueError("No visible manual cutoff in the RacketVision test split")
    complete, issued, offsets, errors = map(np.asarray, zip(*rows, strict=True))
    result = {
        "revision": release.revision,
        "split": "official held-out test match IDs",
        "n_test_clips": len(test),
        "n_test_matches": len({match for match, _ in test}),
        "n_training_donor_tracks": len(model.clips),
        "n_training_donor_matches": len(model_matches),
        "short_horizon_checkpoint": str(short_model.checkpoint) if short_model else None,
        "manual_cutoffs": len(rows),
        "issued_trajectories": int(issued.sum()),
        "cutoff_stride_s": STRIDE_S,
        "target_tolerance_s": TOLERANCE_S,
        "protocol": "Replay every frame in presentation order. Score at visible manual marks spaced at least 0.4 s apart in each scene. At each nominal lead, use a nearby visible mark from the same scene. Compare both methods only where the viewer issued a trajectory and a target exists. The interval resamples whole supplied match IDs and refers to trajectory error minus last-position error.",
        "metrics": _readout(np.asarray(groups), complete, offsets, errors),
        "elapsed_s": round(monotonic() - start, 2),
    }
    out = outputs_root() / "match_view" / "trajectory_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as directory:
        stage = Path(directory) / out.name
        stage.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        stage.replace(out)
    return out
