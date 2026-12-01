# Save the local footage overlay, its source coordinates, and a separate scientific figure.
from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from rogernet.config import outputs_root
from rogernet.match_view.figure import save_figure
from rogernet.match_view.playback import moments
from rogernet.match_view.render import draw_frame


def snapshot(clip, after, predictor, trajectory_model, *, characters=False):
    with closing(moments(clip, after, predictor, trajectory_model)) as stream:
        for moment in stream:
            trajectory = moment.trajectory
            if trajectory is None or moment.frame.ball_xy is None:
                continue
            frame = moment.frame
            directory = outputs_root() / "match_view"
            directory.mkdir(parents=True, exist_ok=True)
            stem = f"{clip.clip_id}_frame{frame.index:05d}"
            if characters:
                stem += "_characters"
            png = directory / f"{stem}.png"
            data = {
                "clip": clip.clip_id,
                "revision": clip.revision,
                "video_sha256": clip.sha256,
                "frame": frame.index,
                "cutoff_s": trajectory.cutoff_s,
                "image_wh": [clip.width, clip.height],
                "manual_ball_px": frame.ball_xy,
                "display": "schematic characters" if characters else "stick figures",
                "trail_xy": moment.trail_xy.tolist(),
                "waypoint_xy": None if moment.waypoint_xy is None else list(moment.waypoint_xy),
                "waypoint_source": moment.waypoint_source,
                "waypoint_time_s": None if moment.waypoint_xy is None else frame.time_s + 0.2,
                "players": moment.players,
                "pose_units": "joints: frame pixels plus confidence; joints3d: estimated body-relative metres",
                "trajectory_xy": trajectory.xy.tolist(),
                "lead_s": trajectory.lead_s.tolist(),
                "forecast_time_s": (trajectory.cutoff_s + trajectory.lead_s).tolist(),
                "turn_index": trajectory.turn_index,
                "training_clip": trajectory.source_clip,
                "training_cutoff_s": trajectory.source_time_s,
                "path_units": "normalized image x,y, origin top left",
                "short_checkpoint": str(predictor.checkpoint)
                if moment.waypoint_source == "model"
                else None,
                "trajectory_model": "Past-only retrieval of a two-second track from another training match",
            }
            with TemporaryDirectory(dir=directory) as temp:
                stage = Path(temp)
                draw_frame(moment, clip.clip_id, characters=characters).save(stage / png.name)
                sidecar = png.with_suffix(".json")
                (stage / sidecar.name).write_text(
                    json.dumps(data, indent=2, allow_nan=False) + "\n"
                )
                (stage / sidecar.name).replace(sidecar)
                (stage / png.name).replace(png)
            for path in save_figure(data, directory / f"{stem}_figure"):
                print(path)
            print(
                f"Forecast from {trajectory.cutoff_s:.2f} to {trajectory.cutoff_s + trajectory.lead_s[-1]:.2f} s · {png}"
            )
            return
    raise ValueError("This clip has no supported exchange at or after the selected time.")
