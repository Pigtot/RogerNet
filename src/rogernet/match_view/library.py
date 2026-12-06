# Prepare local ATP study movies and timestamped ball marks for native playback.

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rogernet.acquisition import inventory
from rogernet.acquisition.youtube import permission_ok
from rogernet.config import data_root, inventory_dir, load_yaml, outputs_root, project_root
from rogernet.video.probe import frame_times, probe


def observations(csv_path: Path, times: np.ndarray, width: int, height: int) -> list[dict]:
    """Map reviewed original frame indices to presentation times and top-left unit coordinates."""
    if len(times) < 2 or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError("The video must have strictly increasing presentation timestamps")
    rows = []
    previous = -1
    with csv_path.open(newline="") as stream:
        reader = csv.DictReader(line for line in stream if not line.startswith("#"))
        if reader.fieldnames != ["frame", "x_px", "y_px"]:
            raise ValueError(f"Unexpected ball mark columns in {csv_path}")
        for mark in reader:
            index = int(mark["frame"])
            if not previous < index < len(times):
                raise ValueError(f"Invalid or unordered frame {index} in {csv_path}")
            previous = index
            row = {"t": float(times[index] - times[0])}
            if mark["x_px"] or mark["y_px"]:
                x, y = float(mark["x_px"]), float(mark["y_px"])
                if not (0 <= x < width and 0 <= y < height):
                    raise ValueError(f"Ball mark outside video dimensions at frame {index}")
                row.update(x=x / width, y=y / height)
            rows.append(row)
    return rows


def prepare_movie(source: Path, destination: Path, existing: Path, spec: dict) -> Path:
    """Reuse the reviewed bytes or produce the original-speed, frame-accurate excerpt."""
    if "trim_start_s" not in spec:
        shutil.copyfile(source, destination)
        return destination
    if existing.is_file() and inventory.sha256_file(existing) == spec["reviewed_movie_sha256"]:
        shutil.copyfile(existing, destination)
        return destination
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-i",
            str(source),
            "-ss",
            str(spec["trim_start_s"]),
            "-t",
            str(spec["trim_duration_s"]),
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-map_metadata",
            "-1",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        check=True,
    )
    return destination


def prepare() -> Path:
    """Rebuild the local library using the acquisition inventory and reviewed frame indices."""
    records = inventory.load()
    probes = json.loads((inventory_dir() / "probes.json").read_text())
    config_dir = project_root() / "configs" / "match_library"
    library = outputs_root() / "Match Library"
    library.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=library) as staging:
        stage = Path(staging)
        for key, spec in load_yaml(config_dir / "movies.yaml").items():
            source_id, source_sha = spec["youtube_id"], spec["source_sha256"]
            src = data_root() / "raw" / "youtube" / source_id / f"{source_id}.mp4"
            info_file = src.with_name("source_info.json")
            for path, digest in [(src, source_sha), (info_file, None)]:
                entry = records.get(inventory.rel(path), {})
                if (
                    entry.get("source_id") != "youtube"
                    or (digest is not None and entry.get("sha256") != digest)
                    or entry.get("sha256") != inventory.sha256_file(path)
                ):
                    raise ValueError(f"Missing or changed acquisition record for {path}")
            meta = json.loads(info_file.read_text())
            if meta.get("id") != source_id or not permission_ok(meta, "creative-commons")[0]:
                raise ValueError(f"Missing Creative Commons source metadata for {source_id}")
            source_probe = probes.get(inventory.rel(src), {})
            if not (
                source_probe.get("sha256") == source_sha
                and source_probe.get("decode_ok")
                and source_probe.get("frame_count_consistent")
                and "scene_cuts_s" in source_probe
            ):
                raise ValueError(f"Run 'rogernet probe --source youtube --scenes' for {src.name}")
            name = f"{key}.mp4"
            movie = prepare_movie(src, stage / name, library / name, spec)
            stats = (
                probe(movie, decode=True, scenes=True) if "trim_start_s" in spec else source_probe
            )
            times = frame_times(movie)
            if not stats["decode_ok"] or len(times) != stats["decoded_frames"]:
                raise ValueError(f"Could not align original video frames in {name}")
            width, height = stats["width"], stats["height"]
            if (width, height) != (1920, 1080):
                raise ValueError(f"Reviewed original full-HD geometry changed in {name}")
            duration = float(times[-1] - times[0] + np.median(np.diff(times)))
            if "trim_duration_s" in spec and abs(duration - spec["trim_duration_s"]) > 0.06:
                raise ValueError(f"Unexpected playback duration in {name}")
            marks = observations(config_dir / f"{key}.csv", times, width, height)
            cuts = sorted(
                {float(cut - times[0]) for cut in stats["scene_cuts_s"]}
                | set(spec.get("cuts_s", []))
            )
            start = spec["start_s"]
            scene_start = max([0.0] + [t for t in cuts if t <= start])
            prefix = [r for r in marks if max(scene_start, start - 1) <= r["t"] <= start][-8:]
            if sum("x" in r for r in prefix) < 2:
                raise ValueError(f"Choose a start time with two reviewed ball marks for {key}")
            sidecar = {
                "schema": 1,
                "title": spec["title"],
                "subtitle": spec["event"],
                "source": f"{meta['uploader']} · YouTube · CC BY",
                "sourceURL": meta["webpage_url"],
                "originalTitle": meta["title"],
                "license": meta["license"],
                "observationSource": "Frame-reviewed ball marks",
                "movieFile": name,
                "videoSHA256": inventory.sha256_file(movie),
                "sourceVideoSHA256": source_sha,
                "sourceStartTime": spec.get("trim_start_s", 0),
                "width": width,
                "height": height,
                "duration": duration,
                "startTime": start,
                "observations": marks,
                "cuts": cuts,
            }
            (stage / f"{key}.roger.json").write_text(
                json.dumps(sidecar, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            )
        for path in sorted(stage.iterdir()):
            path.replace(library / path.name)
    return library


if __name__ == "__main__":
    print(prepare())
