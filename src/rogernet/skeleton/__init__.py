# ------------------------------------------------------------
# rogernet.skeleton — 3D skeletal tennis motion: stick-figure players, rackets, ball, renderer.
#
#   body.py        17-joint skeleton convention (H36M order), bone lengths, two-bone IK, mappings
#                  to COCO-17 (2D detectors) and the Tennis-MoCap BVH joints
#   racket.py      rigid racket geometry + rotation representations (matrix, quaternion, 6D)
#   animate.py     Milestone A: PROCEDURAL (hand-written, not learned) poses + rackets driven by a
#                  synthetic rally from rogernet.rally.world (both players, ball, events)
#   motion_io.py   the SAVED motion file (npz arrays + json meta with units and provenance);
#                  the renderer reads only this
#   metrics.py     physical-plausibility checks: bone lengths, foot sliding, racket-hand
#                  attachment, racket-ball contact miss, joint speeds
#   render3d.py    static scientific figures (4 camera views, storyboards, swing paths,
#                  diagnostics) + optional MP4, from a saved motion file only
#   experiment.py  `python -m rogernet skeleton demo|render`
#
# Coordinates: the court frame of rogernet.rally (metres, origin = centre of the net on the
# ground, x along the court, y across, z up). Player A defends x < 0 (blue), B x > 0 (orange).
# Reuses rogernet.rally (court, world simulator, ball flight) and does NOT modify it.
# ------------------------------------------------------------
