# Native playback of the same frame stream used for the local PNG preview.
from __future__ import annotations

from contextlib import closing
from time import monotonic

import numpy as np
from matplotlib.artist import Artist
from PIL import Image

from rogernet.match_view.cache import open_poses
from rogernet.match_view.render import draw_frame
from rogernet.match_view.session import MatchSession
from rogernet.match_view.source import frames


def moments(clip, forecast_after, predictor, trajectory_model=None):
    session = MatchSession(
        clip.width, clip.height, forecast_after, predictor, trajectory_model=trajectory_model
    )
    with open_poses(clip) as poses, closing(frames(clip)) as stream:
        for frame in stream:
            moment = session.advance(frame, poses.detect(frame))
            if frame.index < len(clip.times_s) - 1:
                yield moment
    # Finish the decoder and publish a complete pose cache before holding the last image.
    yield moment


class ReplayImage(Artist):
    """Paint the already composed RGB frame into the native canvas, preserving its aspect."""

    image = None

    def draw(self, renderer):
        if self.image is None:
            return
        width, height = map(int, self.figure.bbox.size)
        scale = min(width / self.image.width, height / self.image.height)
        size = max(1, round(self.image.width * scale)), max(1, round(self.image.height * scale))
        x, y = (width - size[0]) // 2, (height - size[1]) // 2
        image = (
            self.image.resize(size, Image.Resampling.NEAREST)
            if size != self.image.size
            else self.image
        )
        # Agg draws from the bottom left and accepts RGBA bytes. Keeping the image in
        # bytes avoids normalising and resampling every video frame as floating-point data.
        rgba = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM).convert("RGBA")
        context = renderer.new_gc()
        try:
            renderer.draw_image(context, x, y, np.array(rgba))
        finally:
            context.restore()


class ReplayWindow:
    """The native timer advances one frame at a time and stays idle when paused."""

    def __init__(self, figure, clip, after, predictor, characters=False, trajectory_model=None):
        self.figure = figure
        self.clip = clip
        self.after = after
        self.predictor = predictor
        self.trajectory_model = trajectory_model
        self.stream = moments(clip, after, predictor, trajectory_model)
        self.artist = figure.add_artist(ReplayImage())
        self.moment = self.error = None
        self.yaw = 30
        self.characters = characters
        self.paused = False
        self.closed = False
        self.wall_origin = None
        self.timer = figure.canvas.new_timer()
        self.timer.add_callback(self.advance)
        figure.canvas.mpl_connect("key_press_event", self.key)
        figure.canvas.mpl_connect("close_event", lambda event: self.close())

    @property
    def ended(self):
        return self.moment is not None and self.moment.frame.index == len(self.clip.times_s) - 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.timer.stop()
        self.stream.close()
        # The application-wide AppKit loop can stay alive after its last window closes.
        # End this replay's own canvas loop on both window close and keyboard exit.
        self.figure.canvas.stop_event_loop()

    def draw(self):
        controls = "← →   rotate poses       C   toggle figures       R   replay       Q   close"
        if self.ended:
            controls = "End of clip       " + controls
        else:
            controls = ("Space   resume" if self.paused else "Space   pause") + "       " + controls
        self.artist.image = draw_frame(
            self.moment,
            self.clip.clip_id,
            yaw=self.yaw,
            playback=controls,
            characters=self.characters,
        )
        self.figure.canvas.draw_idle()

    def _schedule_next(self):
        frame = self.moment.frame
        now = monotonic()
        if self.wall_origin is None:
            self.wall_origin = now - frame.time_s
        # Absolute presentation times avoid accumulating decoder, draw and timer delays.
        next_due = self.wall_origin + self.clip.times_s[frame.index + 1]
        self.timer.interval = max(1, round((next_due - now) * 1000))
        self.timer.start()

    def advance(self):
        import matplotlib.pyplot as plt

        self.timer.stop()
        try:
            self.moment = next(self.stream)
            self.draw()
            if not self.ended:
                self._schedule_next()
        except Exception as exc:  # noqa: BLE001 — re-raised outside the native timer callback.
            self.error = exc
            self.close()
            plt.close(self.figure)

    def key(self, event):
        import matplotlib.pyplot as plt

        if event.key in ("q", "escape"):
            self.close()
            plt.close(self.figure)
        elif event.key == "r":
            self.timer.stop()
            self.stream.close()
            self.stream = moments(self.clip, self.after, self.predictor, self.trajectory_model)
            self.paused = False
            self.wall_origin = None
            self.advance()
        elif event.key in ("left", "right"):
            self.yaw += 15 if event.key == "right" else -15
            self.draw()
        elif event.key == "c":
            self.characters = not self.characters
            self.draw()
        elif event.key == " " and not self.ended:
            self.paused = not self.paused
            if self.paused:
                self.timer.stop()
                self.draw()
            else:
                self.wall_origin = None
                self.draw()
                self._schedule_next()


def play(clip, forecast_after, predictor, *, characters=False, trajectory_model=None):
    import matplotlib

    matplotlib.use("MacOSX")
    import matplotlib.pyplot as plt

    with plt.rc_context({"toolbar": "None"}):
        figure = plt.figure(figsize=(12.84, 6.33), dpi=100, facecolor="white")
    figure.canvas.manager.set_window_title(f"RogerNet · {clip.clip_id}")
    window = ReplayWindow(figure, clip, forecast_after, predictor, characters, trajectory_model)
    try:
        window.advance()
        if window.error is None:
            plt.show(block=False)
            # macOS can destroy the native figure before delivering a close_event
            # to Python. Check the registered window even when the replay is paused.
            while not window.closed and plt.fignum_exists(figure.number):
                figure.canvas.start_event_loop(timeout=0.25)
        if window.error is not None:
            raise window.error
    finally:
        window.close()
        plt.close(figure)
