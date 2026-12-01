# RacketVision loader for prefix-only ball forecasting from sparse manual labels.

from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from rogernet.acquisition.inventory import load, rel, sha256_file
from rogernet.config import inventory_dir, project_root, sources
from rogernet.video.probe import frame_times

SOURCE = "racketvision-tennis"
SPLITS = ("train", "val", "test")
RACKET_KEYPOINTS = ("top", "bottom", "handle", "left", "right")
_TIME_EPSILON = 1e-5  # ffprobe timestamps are rounded to microseconds.


@dataclass(frozen=True)
class RacketVisionSpec:
    prefix_s: float = 1.0
    horizons_s: tuple[float, ...] = (0.2, 0.5)
    stride_s: float = 0.12
    min_visible: int = 2
    max_prefix_labels: int = 8
    target_tolerance_s: float = 0.06
    include_racket: bool = False

    def __post_init__(self) -> None:
        horizons = tuple(self.horizons_s)
        if not horizons or tuple(sorted(set(horizons))) != horizons:
            raise ValueError("Forecast horizons must be nonempty, unique and increasing")
        if not all(np.isfinite(s) and s > 0 for s in (self.prefix_s, self.stride_s, *horizons)):
            raise ValueError("Prefix, stride and forecast horizons must be positive finite seconds")
        if not 0 <= self.target_tolerance_s < horizons[0]:
            raise ValueError(
                "Target tolerance must be nonnegative and smaller than the first horizon"
            )
        if not 1 <= self.min_visible <= self.max_prefix_labels:
            raise ValueError("min_visible must be between 1 and max_prefix_labels")
        object.__setattr__(self, "horizons_s", horizons)


@dataclass(frozen=True)
class RacketVisionData:
    windows: dict[str, dict[str, np.ndarray]]
    splits: dict[str, list[str]]
    image_shape: tuple[int, int]
    provenance: dict


@dataclass(frozen=True)
class RacketVisionClip:
    """Sparse annotations in original image pixels, indexed by presentation-order frame."""

    clip_id: str
    path: Path
    width: int
    height: int
    revision: str
    sha256: str
    times_s: np.ndarray
    cuts_s: np.ndarray
    label_frames: np.ndarray
    label_xy: np.ndarray


@dataclass(frozen=True)
class RacketVisionRelease:
    """One verified local release used by training and frame-by-frame playback."""

    root: Path
    inventory: dict
    probes: dict
    revision: str
    image_shape: tuple[int, int]
    groups: dict[str, list[tuple[str, str]]]

    @classmethod
    def open(cls) -> RacketVisionRelease:
        root = project_root() / sources()[SOURCE]["local_dir"] / "tennis"
        inventory = load()
        meta = root / "info" / "metainfo.json"
        revision = _record(meta, inventory)["revision"]
        height, width, _ = json.loads(meta.read_text())["image_shape"]
        probes = json.loads((inventory_dir() / "probes.json").read_text())
        return cls(
            root,
            inventory,
            probes,
            revision,
            (height, width),
            _split_clips(root, inventory, revision),
        )

    def clip(self, match: str, rally: str) -> RacketVisionClip:
        """Read the same pinned video, manual labels, and timing checks for each caller."""
        if not any((match, rally) in pairs for pairs in self.groups.values()):
            raise ValueError(f"Unknown clip in this RacketVision release: {match}_{rally}")
        video = self.root / "videos" / f"{match}_{rally}.mp4"
        labels = self.root / "all" / match / "csv" / f"{rally}_ball.csv"
        record = _record(video, self.inventory, self.revision)
        times, cuts = _verified_times(video, self.probes, record, self.image_shape)
        _record(labels, self.inventory, self.revision)
        indices, xy = _manual_ball(labels, len(times), self.image_shape)
        height, width = self.image_shape
        return RacketVisionClip(
            f"{match}_{rally}",
            video,
            width,
            height,
            self.revision,
            record["sha256"],
            times,
            cuts,
            indices,
            xy,
        )


# --- Verify the release and align manual labels to video time ---


def _record(path: Path, inventory: dict, revision: str | None = None) -> dict:
    entry = inventory.get(rel(path), {})
    if entry.get("source_id") != SOURCE or not entry.get("revision") or not entry.get("sha256"):
        raise ValueError(
            f"RacketVision file is missing a pinned acquisition inventory record: {path}"
        )
    if revision is not None and entry["revision"] != revision:
        raise ValueError(f"RacketVision file is from another revision: {path}")
    if entry.get("hash_ok") is False or sha256_file(path) != entry["sha256"]:
        raise ValueError(f"RacketVision file does not match its recorded SHA-256: {path}")
    return entry


def _split_clips(root: Path, inventory: dict, revision: str) -> dict[str, list[tuple[str, str]]]:
    matches: dict[str, str] = {}
    clips_seen = set()
    groups = {}
    for split in SPLITS:
        path = root / "info" / f"{split}.json"
        _record(path, inventory, revision)
        groups[split] = []
        for match, rally in json.loads(path.read_text()):
            if Path(match).name != match or Path(rally).name != rally or not match or not rally:
                raise ValueError(
                    f"Invalid RacketVision match/rally identifier: {match!r}, {rally!r}"
                )
            if matches.setdefault(match, split) != split or (match, rally) in clips_seen:
                raise ValueError(
                    f"RacketVision split repeats a clip or crosses a supplied match ID: {match}"
                )
            clips_seen.add((match, rally))
            groups[split].append((match, rally))
    return groups


def _manual_ball(
    path: Path, n_frames: int, image_shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image_shape
    by_frame = {}
    with path.open(newline="") as fh:
        rows = csv.DictReader(fh)
        if set(rows.fieldnames or ()) != {"Frame", "Visibility", "X", "Y"}:
            raise ValueError(f"Unrecognized RacketVision manual ball CSV columns: {path}")
        for row in rows:
            frame, visible, x, y = (int(row[k]) for k in ("Frame", "Visibility", "X", "Y"))
            if frame in by_frame or not 0 <= frame < n_frames or visible not in (0, 1):
                raise ValueError(f"Invalid RacketVision frame index or visibility in {path}: {row}")
            if visible and not (0 <= x < width and 0 <= y < height):
                raise ValueError(
                    f"Visible RacketVision label is outside the image in {path}: {row}"
                )
            by_frame[frame] = (x, y) if visible else (np.nan, np.nan)
    indices = np.asarray(sorted(by_frame), dtype=np.int64)
    xy = np.asarray([by_frame[i] for i in indices], dtype=np.float32).reshape(-1, 2)
    return indices, xy


def _manual_rackets(path: Path, clips: list[tuple[str, str]], image_shape: tuple[int, int]):
    """Index the release's COCO racket labels by clip and exact video frame."""
    data = json.loads(path.read_text())
    categories = [c["id"] for c in data["categories"] if c["name"] == "tennis_racket"]
    if len(categories) != 1:
        raise ValueError(f"Expected one tennis_racket category in {path}")

    height, width = image_shape
    frames_by_clip: dict[tuple[str, str], dict[int, list[np.ndarray]]] = {
        clip: {} for clip in clips
    }
    image_index = {}
    indexed_frames = set()
    for image in data["images"]:
        video_path = Path(image["file_name"])
        parts = video_path.parts
        if (
            len(parts) != 4 or parts[1] != "frame" or video_path.suffix != ".jpg"
            or not video_path.stem.isascii() or not video_path.stem.isdecimal()
            or (image["height"], image["width"]) != image_shape
        ):
            raise ValueError(f"Unrecognized RacketVision COCO image in {path}: {image}")
        clip = (parts[0], parts[2])
        frame = int(video_path.stem)
        identity = (clip, frame)
        if clip not in frames_by_clip or image["id"] in image_index or identity in indexed_frames:
            raise ValueError(f"RacketVision COCO repeats or crosses a split: {image}")
        image_index[image["id"]] = identity
        indexed_frames.add(identity)

    outside_image = 0
    for annotation in data["annotations"]:
        if annotation["category_id"] != categories[0]:
            continue
        if annotation["image_id"] not in image_index:
            raise ValueError(f"Racket label has no corresponding image in {path}: {annotation['id']}")
        values = np.asarray(annotation["keypoints"], dtype=float)
        if values.shape != (3 * len(RACKET_KEYPOINTS),):
            raise ValueError(f"Expected five racket keypoints in {path}: {annotation['id']}")
        x, y, visibility = values.reshape(-1, 3).T
        if not np.isfinite(values).all() or not np.isin(visibility, [0, 1]).all():
            raise ValueError(f"Invalid tennis racket keypoint in {path}: {annotation['id']}")
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        outside_image += int(((visibility == 1) & ~inside).sum())
        # In this release num_keypoints can equal five even when every point is missing.
        keep = (visibility == 1) & inside
        clip, frame = image_index[annotation["image_id"]]
        instances = frames_by_clip[clip].setdefault(frame, [])
        if keep.any():
            instances.append(np.where(keep[:, None], np.column_stack((x, y)), np.nan))
    return frames_by_clip, outside_image


def _verified_times(video: Path, probes: dict, record: dict, image_shape: tuple[int, int]):
    probe = probes.get(rel(video), {})
    if (
        probe.get("sha256") != record["sha256"]
        or probe.get("source_id") != SOURCE
        or not probe.get("decode_ok")
        or not probe.get("frame_count_consistent")
        or (probe.get("height"), probe.get("width")) != image_shape
        or "scene_cuts_s" not in probe
    ):
        raise ValueError(f"RacketVision video needs a current decode and scene-cut probe: {video}")
    t = frame_times(video)
    if (
        len(t) != probe["decoded_frames"]
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or len(t) < 2
        or abs(t[0] - probe["first_pts_s"]) > _TIME_EPSILON
        or abs(t[-1] - probe["last_pts_s"]) > _TIME_EPSILON
    ):
        raise ValueError(f"RacketVision video timestamps disagree with its decode probe: {video}")
    cuts = np.asarray(probe["scene_cuts_s"], dtype=float)
    if not np.isfinite(cuts).all():
        raise ValueError(f"RacketVision video has invalid scene-cut timestamps: {video}")
    return t - t[0], cuts - t[0]


def cut_frames(times_s: np.ndarray, cuts_s: np.ndarray) -> np.ndarray:
    """First frame in each shot after a detected camera cut (allow timestamp rounding)."""
    return np.searchsorted(times_s, cuts_s - _TIME_EPSILON)


# --- Pick observations and scoring labels on opposite sides of the cutoff ---


def _rackets_on_ball_frames(
    frame: np.ndarray, xy: np.ndarray, rackets: dict[int, list[np.ndarray]]
) -> np.ndarray:
    """Choose one same-frame racket without inferring which player holds it."""
    if not set(rackets).issubset(frame):
        raise ValueError("RacketVision COCO and manual ball annotations disagree on frame indices")
    positions = np.full((len(frame), len(RACKET_KEYPOINTS), 2), np.nan, dtype=np.float32)
    last_ball = None
    for k, (index, ball) in enumerate(zip(frame, xy, strict=True)):
        if np.isfinite(ball).all():
            last_ball = ball
        instances = rackets.get(index)
        if not instances or last_ball is None:
            continue
        # Choose by available keypoint centroid. File order breaks exact ties.
        nearest = min(instances, key=lambda points: np.linalg.norm(np.nanmean(points, axis=0) - last_ball))
        positions[k] = nearest
    return positions


def _clip_windows(
    t: np.ndarray,
    cuts: np.ndarray,
    frame: np.ndarray,
    xy: np.ndarray,
    match: str,
    rally: str,
    spec: RacketVisionSpec,
    *,
    rackets: dict[int, list[np.ndarray]] | None = None,
) -> dict[str, np.ndarray]:
    p, h = spec.max_prefix_labels, len(spec.horizons_s)
    horizons = np.asarray(spec.horizons_s)
    annotated_t = t[frame]
    visible = np.isfinite(xy).all(axis=1)
    visible_frame, visible_xy = frame[visible], xy[visible]
    cuts_at = cut_frames(t, cuts)
    boundaries = np.unique(np.r_[0, cuts_at, len(t)])

    cutoff_frames, prefix_slices, target_positions = [], [], []
    for first, stop in pairwise(boundaries):
        # Use actual timestamps even when two consecutive video frames are unevenly spaced.
        earliest, latest = t[first] + spec.prefix_s, t[stop - 1] - horizons[-1]
        grid = np.arange(earliest, latest + _TIME_EPSILON, spec.stride_s)
        cutoffs = np.unique(np.searchsorted(t, grid - _TIME_EPSILON))
        segment_targets = np.flatnonzero((visible_frame >= first) & (visible_frame < stop))
        for cutoff in cutoffs[t[cutoffs] <= latest + _TIME_EPSILON]:
            t0 = t[cutoff]
            left = np.searchsorted(annotated_t, t0 - spec.prefix_s - _TIME_EPSILON)
            right = np.searchsorted(frame, cutoff, side="right")
            left = max(left, right - p, np.searchsorted(frame, first))
            if visible[left:right].sum() < spec.min_visible:
                continue

            eligible_targets = segment_targets[visible_frame[segment_targets] > cutoff]
            # Compare every model at the requested horizon to the same nearby visible label.
            # Never interpolate across observations or use a target to decide input eligibility.
            chosen = np.full(h, -1, dtype=int)
            if len(eligible_targets):
                distances = np.abs(t[visible_frame[eligible_targets], None] - t0 - horizons)
                nearest = distances.argmin(axis=0)
                allowed = distances[nearest, np.arange(h)] <= spec.target_tolerance_s + 1e-9
                chosen[allowed] = eligible_targets[nearest[allowed]]
            cutoff_frames.append(cutoff)
            prefix_slices.append(slice(left, right))
            target_positions.append(chosen)

    cut_index = np.asarray(cutoff_frames, dtype=int)
    n = len(cut_index)
    t0 = t[cut_index]
    prefix_obs = np.full((n, p, 2), np.nan, dtype=np.float32)
    prefix_t = np.full((n, p), -spec.prefix_s)
    for i, kept in enumerate(prefix_slices):
        size = kept.stop - kept.start
        prefix_obs[i, -size:] = xy[kept]
        prefix_t[i, -size:] = annotated_t[kept] - t0[i]

    chosen = np.asarray(target_positions, dtype=int).reshape(n, h)
    future_mask = chosen >= 0
    future_obs = np.full((n, h, 2), np.nan, dtype=np.float32)
    future_obs[future_mask] = visible_xy[chosen[future_mask]]
    target_frame = np.full((n, h), -1, dtype=int)
    target_frame[future_mask] = visible_frame[chosen[future_mask]]
    future_t = np.full((n, h), np.nan)
    scored_rows, scored_horizons = np.where(future_mask)
    future_t[scored_rows, scored_horizons] = t[target_frame[future_mask]] - t0[scored_rows]
    match_id = np.repeat(match, n)
    outputs = {
        "prefix_obs": prefix_obs,
        "prefix_mask": np.isfinite(prefix_obs).all(axis=2),
        "prefix_t": prefix_t,
        "future_obs": future_obs,
        "future_true": future_obs,
        "future_mask": future_mask,
        "future_t": future_t,
        "target_offset_s": future_t - horizons,
        "target_frame": target_frame,
        "match_id": match_id,
        "clip_id": np.repeat(f"{match}_{rally}", n),
        "traj_id": match_id,
        "t0": t0,
        "cut_index": cut_index,
    }
    if rackets is not None:
        racket_xy = _rackets_on_ball_frames(frame, xy, rackets)
        prefix_racket = np.full((n, p, len(RACKET_KEYPOINTS), 2), np.nan, dtype=np.float32)
        for i, kept in enumerate(prefix_slices):
            prefix_racket[i, -(kept.stop - kept.start):] = racket_xy[kept]
        # Discard candidates selected using ball marks before this prefix or camera segment.
        # After the first visible ball within the prefix, the selection only uses that history.
        prefix_racket[~np.logical_or.accumulate(outputs["prefix_mask"], axis=1)] = np.nan
        outputs["prefix_racket"] = prefix_racket
        outputs["prefix_racket_mask"] = np.isfinite(prefix_racket).all(axis=-1)
    return outputs


def load_racketvision(spec: RacketVisionSpec = RacketVisionSpec(), *,
                      splits: tuple[str, ...] = SPLITS) -> RacketVisionData:
    """Load the pinned local release with official match-ID splits and measured frame time."""
    source = sources()[SOURCE]
    release = RacketVisionRelease.open()
    image_shape = release.image_shape
    # A validation study can load only train/val labels. Group IDs are still
    # checked for overlap against all official split lists when the release opens.
    if not splits or len(set(splits)) != len(splits) or set(splits) - set(SPLITS):
        raise ValueError("Choose unique split names from train, val and test")
    groups = {name: release.groups[name] for name in splits}
    racket_by_clip = {}
    racket_audit = {}
    if spec.include_racket:
        for split, clips in groups.items():
            racket_path = release.root / "info" / f"{split}_coco.json"
            _record(racket_path, release.inventory, release.revision)
            split_rackets, outside = _manual_rackets(racket_path, clips, image_shape)
            racket_by_clip.update(split_rackets)
            racket_audit[split] = {
                "annotated_frames": sum(len(frames) for frames in split_rackets.values()),
                "visible_keypoints_outside_image": outside,
            }

    def load_clip(pair: tuple[str, str]) -> dict[str, np.ndarray]:
        match, rally = pair
        clip = release.clip(match, rally)
        return _clip_windows(
            clip.times_s, clip.cuts_s, clip.label_frames, clip.label_xy, match, rally, spec,
            rackets=racket_by_clip.get(pair),
        )

    windows = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for split, clips in groups.items():
            parts = list(pool.map(load_clip, clips))
            if not parts:
                raise ValueError(f"No RacketVision clips for split {split!r}")
            windows[split] = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}

    provenance = {
        "source": SOURCE,
        "url": source["url"],
        "revision": release.revision,
        "licence": source["licence"],
        "image_shape_hw": list(image_shape),
        "rights_note": source["rights_note"],
        "inputs": "Sparse manual ball labels (image pixels, x right/y down), timestamps and visibility. "
        "No dense tracks, rackets, player tracks, background or video pixels enter the model.",
        "label_path": "tennis/all/<match>/csv/<rally>_ball.csv",
        "time": "Sorted FFprobe video-packet presentation timestamps, relative to first frame, "
        "checked against the matching acquisition decode and scene-cut probe.",
        "visibility": "Invisible or unannotated observations carry a missing mask and no coordinate.",
        "targets": "Nearest visible manual label after cutoff within tolerance and in the same camera segment. "
        "Scores compare nominal-horizon predictions with labels at recorded nearby times.",
        "target_tolerance_s": spec.target_tolerance_s,
        "horizons_s": list(spec.horizons_s),
        "eligible_cutoffs": "Full nominal prefix and horizon in the same camera segment; enough visible past "
        "labels. Cutoffs with no eligible target remain in the coverage denominator.",
        "split": "Official train/val/test clip lists checked for disjoint supplied match IDs. "
        "Original broadcast match identities could not be verified independently.",
        "event_labels": "No trusted racket-contact or bounce labels used; spans may cross play events.",
        "clips_by_split": {
            split: [f"{match}_{rally}" for match, rally in clips] for split, clips in groups.items()
        },
    }
    if spec.include_racket:
        provenance["inputs"] = (
            "Sparse manual ball and racket labels (image pixels, x right/y down), timestamps "
            "and visibility. Dense tracks, player tracks, background and video pixels were excluded."
        )
        provenance["racket_labels"] = {
            "path": "tennis/info/{train,val,test}_coco.json, category tennis_racket",
            "keypoint_order": list(RACKET_KEYPOINTS),
            "visibility": "The pinned tennis COCO files use 1 for visible and 0 for unavailable. "
            "Points outside the recorded frame bounds are masked.",
            "alignment": "Exact frame indices shared with the manual ball CSVs. "
            "Timestamps are shared with prefix_t. No imputation or interpolation.",
            "instance_selection": "If several rackets are visible, use the smallest distance "
            "from the mean available keypoint coordinates to the latest visible ball at or "
            "before that token, within the current prefix. Ties follow annotation order. "
            "No player identity is inferred.",
            "cutoff": "Racket labels appear only in the prefix. No future_rkt fields are read.",
            "source_counts": racket_audit,
        }
    splits = {split: sorted({match for match, _ in clips}) for split, clips in groups.items()}
    return RacketVisionData(windows, splits, image_shape, provenance)
