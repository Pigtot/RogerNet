# Follow both players and update one shot-and-return forecast at each presentation time.
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

from rogernet.match_view.ball import BallTracker, in_frame
from rogernet.match_view.short_horizon import HORIZON_S
from rogernet.match_view.source import MatchFrame
from rogernet.match_view.trajectory import BallTrajectory


@dataclass
class Moment:
    frame: MatchFrame
    players: dict[str, dict]
    ball_xy: np.ndarray | None
    ball_source: Literal["label", "estimated", "missing"]
    trail_xy: np.ndarray
    waypoint_xy: np.ndarray | None
    waypoint_source: Literal["model", "velocity"] | None
    trajectory: BallTrajectory | None


class MatchSession:
    """A rolling forecast using only labels, pixels and player poses available by now."""

    def __init__(
        self, width: int, height: int, forecast_after: float, predictor=None, trajectory_model=None
    ):
        self.width = width
        self.height = height
        self.forecast_after = forecast_after
        self.predictor = predictor
        self.trajectory_model = trajectory_model
        self.history_s = max(1.0, predictor.spec.prefix_s) if predictor else 1.0
        self.samples = deque()
        self.previous = {}
        self.scene_start = 0.0
        self.ball = BallTracker()

    def _players(self, people, now):
        # This view assumes the camera looks down the length of a singles court.
        # Keep each half separate when one player disappears or the detector changes order.
        best = {}
        for person in people:
            joints = person["joints"]
            if "root" not in joints:
                continue
            x, y, _ = joints["root"]
            x, y = x / self.width, y / self.height
            if not (0.10 <= x <= 0.90 and 0.13 <= y <= 0.94):
                continue
            side = "far" if y < 0.45 else "near"
            prev = self.previous.get(side)
            if prev and now - prev[2] <= 0.4:
                score = (x - prev[0]) ** 2 + (y - prev[1]) ** 2
            else:
                # On first sight favour the middle of play over sideline officials.
                centre_y = 0.73 if side == "near" else 0.25
                score = (x - 0.5) ** 2 + 2 * (y - centre_y) ** 2
            if side not in best or score < best[side][0]:
                best[side] = score, person, (x, y, now)
        self.previous.update({side: item[2] for side, item in best.items()})
        return {side: item[1] for side, item in best.items()}

    def advance(self, frame: MatchFrame, people) -> Moment:
        now = frame.time_s
        if frame.reset:
            self.samples.clear()
            self.previous.clear()
            self.scene_start = now
        players = self._players(people, now)
        if frame.annotated:
            point = frame.ball_xy
            x, y = (
                (float("nan"), float("nan"))
                if point is None
                else (point[0] / self.width, point[1] / self.height)
            )
            self.samples.append((now, x, y))
        while self.samples and self.samples[0][0] < now - self.history_s - 1e-5:
            self.samples.popleft()

        point, velocity, source, trail = self.ball.advance(frame)
        if self.trajectory_model is not None and (frame.reset or point is None):
            self.trajectory_model.reset()
        waypoint = waypoint_source = trajectory = None
        if point is not None and now >= self.forecast_after:
            # The transformer only receives the sparse manual rows used during training.
            # Frame-based estimates improve the marker and the geometric fallback.
            if self.predictor is not None:
                prediction = self.predictor.predict(
                    now,
                    self.samples,
                    image_size=(self.width, self.height),
                    scene_start_s=self.scene_start,
                )
                if prediction is not None and in_frame(np.asarray(prediction)):
                    waypoint, waypoint_source = np.asarray(prediction), "model"
            if waypoint is None and velocity is not None:
                prediction = point + HORIZON_S * velocity
                if in_frame(prediction):
                    waypoint, waypoint_source = prediction, "velocity"
            if self.trajectory_model is not None:
                trajectory = self.trajectory_model.predict(
                    now,
                    self.samples,
                    point,
                    velocity,
                    waypoint_xy=waypoint if waypoint_source == "model" else None,
                )
        return Moment(frame, players, point, source, trail, waypoint, waypoint_source, trajectory)
