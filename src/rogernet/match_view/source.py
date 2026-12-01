# Match-view input: emit a decoded frame with only that frame's manual ball annotation.

from __future__ import annotations

from collections.abc import Generator
from contextlib import closing
from dataclasses import dataclass

import numpy as np

from rogernet.data.racketvision import RacketVisionClip, RacketVisionRelease, cut_frames
from rogernet.video.frames import stream_rgb

DEFAULT_CLIP = "match100_000"


@dataclass(frozen=True)
class MatchFrame:
    index: int
    time_s: float
    rgb: np.ndarray
    ball_xy: tuple[float, float] | None
    annotated: bool
    reset: bool  # The first frame, or the first frame on the new side of a detected camera cut.


def open_clip(clip_id: str = DEFAULT_CLIP) -> RacketVisionClip:
    """Open one clip by its release ID, using the same file checks as the training loader."""
    match, sep, rally = clip_id.rpartition("_")
    if not sep or not match or not rally:
        raise ValueError(f"Expected a RacketVision clip ID such as {DEFAULT_CLIP}, got {clip_id!r}")
    return RacketVisionRelease.open().clip(match, rally)


def frames(clip: RacketVisionClip) -> Generator[MatchFrame, None, None]:
    """Yield original-resolution frames; no interpolation or look-ahead across labels."""
    resets = {0, *cut_frames(clip.times_s, clip.cuts_s)}
    labels = dict(zip(clip.label_frames, clip.label_xy, strict=True))
    with closing(stream_rgb(clip.path, clip.width, clip.height)) as images:
        for index, (time_s, rgb) in enumerate(zip(clip.times_s, images, strict=True)):
            point = labels.get(index)
            xy = None
            if point is not None and np.isfinite(point).all():
                xy = (float(point[0]), float(point[1]))
            yield MatchFrame(index, float(time_s), rgb, xy, point is not None, index in resets)
