# ------------------------------------------------------------
# test_motion.py — the player-motion transformer pipeline: behaviour checks.
#
#   * BVH forward kinematics matches a hand-computed rotation
#   * real Tennis-MoCap: rigid bones, metres, z up, left stays left (skipped if data missing)
#   * folds hold out people: every player tested once, no player in two roles in a fold
#   * windows are causal: changing frames after the cutoff cannot change the model input
#   * the zero-velocity baseline really predicts "stay at the t0 pose"
#   * the app's hip frame: pelvis at 0, hips facing +x every frame, bone lengths unchanged,
#     and the same answer whatever way the whole body was turned (as Apple Vision reports it)
#   * MLX-trained weights give the same outputs in PyTorch
# ------------------------------------------------------------

from __future__ import annotations

import numpy as np
import pytest

from rogernet.motion import baselines as B
from rogernet.motion import windows as W
from rogernet.motion.bvh import forward_kinematics, parse
from rogernet.motion.mocap import MocapTake, load_all, mocap_dir
from rogernet.skeleton.body import J, bone_lengths

TINY_BVH = """HIERARCHY
ROOT Hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Chest
  {
    OFFSET 0 10 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 5 0
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.01
1 2 3 0 0 0 0 0 0
1 2 3 90 0 0 0 0 0
"""


def test_bvh_forward_kinematics_hand_computed(tmp_path):
    p = tmp_path / "tiny.bvh"
    p.write_text(TINY_BVH)
    b = parse(p)
    pos = forward_kinematics(b)
    assert b.names == ["Hips", "Chest", "Chest_end"]
    assert np.allclose(pos[0], [[1, 2, 3], [1, 12, 3], [1, 17, 3]])
    # root turned +90° about Z: a bone along +Y now points along −X
    assert np.allclose(pos[1], [[1, 2, 3], [-9, 2, 3], [-14, 2, 3]])


@pytest.fixture(scope="module")
def takes():
    if not (mocap_dir() / "labels.csv").exists():
        pytest.skip("Tennis-MoCap not downloaded (python -m rogernet acquire fetch tennis-mocap)")
    return load_all()


def test_real_mocap_units_orientation_and_rigid_bones(takes):
    t = takes[0]
    bl = bone_lengths(t.joints)
    assert bl.std(0).max() < 1e-6  # rigid skeleton
    assert 0.25 < np.linalg.norm(t.joints[0, J["l_knee"]] - t.joints[0, J["l_hip"]]) < 0.6  # metres
    med = np.median(t.joints[..., 2], axis=0)
    assert med[J["head"]] > med[J["pelvis"]] > med[J["r_ankle"]]  # z is up
    # after facing the hips to +x, the LEFT hip must be on +y (no mirror flip in the axis swap)
    o, R = W.canonical_transform(t.joints[100])
    c = (t.joints[100] - o) @ R.T
    assert c[J["l_hip"], 1] > 0 > c[J["r_hip"], 1]


def test_folds_hold_out_people():
    players = [f"p{i}" for i in range(16)]
    folds = W.people_folds(players, seed=0)
    tested = sorted(p for f in folds for p in f["test"])
    assert tested == sorted(players)  # everyone tested exactly once
    for f in folds:
        assert not (
            set(f["train"]) & set(f["val"])
            or set(f["train"]) & set(f["test"])
            or set(f["val"]) & set(f["test"])
        )
        assert len(f["train"]) + len(f["val"]) + len(f["test"]) == 16


def _synthetic_take(seed=0, T=600):
    rng = np.random.default_rng(seed)
    base = np.zeros((17, 3))
    base[J["l_hip"]], base[J["r_hip"]] = [0, 0.1, 0.9], [0, -0.1, 0.9]
    base[J["pelvis"]] = [0, 0, 0.9]
    walk = np.cumsum(rng.normal(0, 0.002, (T, 17, 3)), axis=0)
    return MocapTake("s.bvh", "p0", "forehand", "regular", 100.0, base + walk)


def test_windows_are_causal():
    spec = W.MotionWindowSpec()
    t1 = _synthetic_take()
    t2 = _synthetic_take()
    cut_frame = 400  # 100 Hz frame index
    ramp = np.linspace(0, 0.5, len(t2.joints) - cut_frame - 1)[:, None, None]
    t2.joints[cut_frame + 1 :] += ramp  # change only the future (smoothly: no glitch-rule skips)
    w1, w2 = W.make_windows([t1], ["p0"], spec), W.make_windows([t2], ["p0"], spec)
    early = w1["t0_s"] <= cut_frame / 100.0
    assert early.sum() > 0
    assert np.array_equal(W.inputs(w1, spec)[early], W.inputs(w2, spec)[early])
    assert not np.array_equal(w1["future"][early], w2["future"][early])  # the tamper is real


def test_zero_velocity_keeps_the_t0_pose():
    spec = W.MotionWindowSpec()
    w = W.make_windows([_synthetic_take()], ["p0"], spec)
    _P, H, _ = spec.steps()
    pos = W.to_positions(B.zero_velocity(w, H), w)
    assert np.allclose(pos, np.repeat(w["prefix"][:, -1:], H, axis=1))


def test_hip_frame_puts_every_frame_on_its_own_hips():
    spec = W.MotionWindowSpec()
    w = W.make_windows([_synthetic_take()], ["p0"], spec)
    h = W.hip_frame(w)
    for k in ("prefix", "future"):
        p = h[k]
        assert np.allclose(p[..., J["pelvis"], :], 0, atol=1e-6)
        hips = p[..., J["r_hip"], :] - p[..., J["l_hip"], :]
        assert np.allclose(hips[..., 0], 0, atol=1e-5)  # hips across the body (along y) …
        assert (hips[..., 1] < 0).all()  # … with the left hip on +y, so the body faces +x
        assert np.allclose(bone_lengths(p), bone_lengths(w[k]), atol=1e-5)
    turned = dict(w)  # turn every frame differently about z: the hip frame must not notice
    rng = np.random.default_rng(0)
    for k in ("prefix", "future"):
        a = rng.uniform(-np.pi, np.pi, w[k].shape[:2])[..., None]
        x, y = w[k][..., 0], w[k][..., 1]
        turned[k] = np.stack(
            [np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y, w[k][..., 2]], -1
        )
    assert np.allclose(W.hip_frame(turned)["prefix"], h["prefix"], atol=1e-5)


def test_mlx_player_transformer_matches_pytorch(tmp_path):
    mx = pytest.importorskip("mlx.core")
    import torch
    from mlx.utils import tree_flatten

    from rogernet.motion.nets import PlayerTransformer
    from rogernet.motion.nets_mlx import PlayerTransformer as MLXPlayerTransformer

    mx.random.seed(0)
    m = MLXPlayerTransformer(50, 50, d=64, heads=4, layers=2, ff=128)
    np.savez(tmp_path / "w.npz", **{k: np.array(v) for k, v in tree_flatten(m.parameters())})
    t = PlayerTransformer(50, 50, d=64, heads=4, layers=2, ff=128)
    z = np.load(tmp_path / "w.npz")
    t.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}, strict=True)
    x = np.random.default_rng(0).standard_normal((3, 50, W.N_IN)).astype(np.float32)
    with torch.no_grad():
        ref = t(torch.tensor(x)).numpy()
    assert np.abs(np.array(m(mx.array(x))) - ref).max() < 1e-4
