# ------------------------------------------------------------
# test_smoke.py — a tiny transformer really trains on CPU and (if present) MPS:
# loss falls on a fixed batch and every gradient is a finite number.
# ------------------------------------------------------------

from rogernet import bench


def test_smoke_training_cpu_and_mps():
    res = bench.smoke()
    assert res["cpu"]["ok"]
    for dev, r in res.items():
        assert r["grads_finite"], dev
        assert r["last_loss"] < r["first_loss"], dev
