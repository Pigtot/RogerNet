# ------------------------------------------------------------
# rogernet.video — open real videos and check they are what we think.
#
#   probe.py         -> ffprobe/ffmpeg: codec, size, duration, frame count,
#                       nominal vs average FPS, true presentation timestamps,
#                       variable-frame-rate / duplicate / corrupt-frame checks,
#                       optional camera-cut (scene change) detection
#   frames.py        -> read individual frames as numpy arrays at exact times
#   contact_sheet.py -> static PNG/PDF grid of frames for human review
# ------------------------------------------------------------
