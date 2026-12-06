# ------------------------------------------------------------
# shot_model.py — a LEARNED event model: "at this racket contact, how will the ball leave?"
#
# Tennis picture: the moment a player hits, the outgoing ball velocity (direction, pace, height)
# is the player's decision. Physics cannot choose it; it can only fly the ball afterwards.
# This small network learns the distribution of outgoing velocities from contacts in the
# TRAINING rallies, as a mixture of K = 3 Gaussians (a "mixture density network"):
#     inputs (12)  contact point (3), incoming ball velocity (3), hitter position (2),
#                  opponent position (2), opponent velocity (2)
#     outputs      K means (3 each), K spreads (3 each, diagonal), K mode weights
# Symmetry: contacts by Player B are rotated 180° about the court centre (x → −x, y → −y), so
# the network always sees "the hitter on the near half". Predictions are rotated back.
#
# Trained in MLX (GPU). For rollouts it runs in plain NumPy from the saved weights (tiny MLP),
# so many rollouts can run in parallel CPU processes; a test checks NumPy = MLX.
# Training labels are SIMULATED contact states (synthetic world truth).
# ------------------------------------------------------------

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from rogernet.rally.flight import first_landing
from rogernet.rally.world import SIDE, ShotContext

N_IN, K_DEFAULT = 12, 3


def contact_features(ctx: ShotContext) -> tuple[np.ndarray, float]:
    """Raw 12 features in the hitter-on-near-half frame + the rotation sign (−1 = rotated)."""
    s = 1.0 if SIDE[ctx.hitter] < 0 else -1.0                  # B: rotate 180° (x, y → −x, −y)
    rot3, rot2 = np.array([s, s, 1.0]), np.array([s, s])
    opp = "B" if ctx.hitter == "A" else "A"
    f = np.concatenate([ctx.contact * rot3, ctx.ball_vel_in * rot3, ctx.players[ctx.hitter] * rot2,
                        ctx.players[opp] * rot2, ctx.player_vel[opp] * rot2])
    return f, s


def contacts_from_rally(rally) -> tuple[np.ndarray, np.ndarray]:
    """(features (n, 12), outgoing velocity targets (n, 3)) from every contact with a known vel_in."""
    X, Y = [], []
    for e in rally.events:
        if e["type"] != "contact" or e.get("vel_out") is None or e["t"] <= 0:
            continue
        i = int(np.argmin(np.abs(rally.t - e["t"])))
        ctx = ShotContext(e["t"], e["player"], np.asarray(e["pos"]), np.asarray(e["vel_in"]),
                          {k: rally.players[k][i] for k in "AB"}, {k: rally.player_vel[k][i] for k in "AB"}, 0)
        f, s = contact_features(ctx)
        X.append(f)
        Y.append(np.asarray(e["vel_out"]) * np.array([s, s, 1.0]))
    return np.array(X).reshape(-1, N_IN), np.array(Y).reshape(-1, 3)


@dataclass
class ShotNorm:
    x_mean: list
    x_std: list
    y_mean: list
    y_std: list

    @classmethod
    def fit(cls, X, Y):
        return cls(X.mean(0).tolist(), (X.std(0) + 1e-6).tolist(), Y.mean(0).tolist(), (Y.std(0) + 1e-6).tolist())


# ---------------------------------------------------------------- MLX network + training


def build_mlx(K: int = K_DEFAULT, hidden: int = 128):
    import mlx.core as mx
    import mlx.nn as nn

    class ShotMDN(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(N_IN, hidden)
            self.l2 = nn.Linear(hidden, hidden)
            self.out = nn.Linear(hidden, K * 7)
            self.K = K

        def __call__(self, x):
            h = nn.gelu(self.l2(nn.gelu(self.l1(x))))
            o = self.out(h).reshape(-1, self.K, 7)
            return o[..., :3], mx.clip(o[..., 3:6], -6, 3), o[..., 6]       # mu, logsig, logits

    return ShotMDN()


def mdn_nll_mlx(mu, logsig, logits, y):
    import mlx.core as mx
    ll = (-0.5 * ((y[:, None] - mu) ** 2) * mx.exp(-2 * logsig) - logsig - 0.5 * math.log(2 * math.pi)).sum(-1)
    logpi = logits - mx.logsumexp(logits, axis=1, keepdims=True)
    return -mx.logsumexp(logpi + ll, axis=1).mean()


def train(X: dict, Y: dict, out: Path, seed: int = 0, K: int = K_DEFAULT, epochs: int = 300, lr: float = 2e-3,
          batch: int = 512, patience: int = 25) -> dict:
    """Fit on train contacts, keep the epoch with the lowest validation NLL. Logs to out/logs."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    norm = ShotNorm.fit(X["train"], Y["train"])
    nx = lambda a: ((a - np.array(norm.x_mean)) / np.array(norm.x_std)).astype(np.float32)  # noqa: E731
    ny = lambda a: ((a - np.array(norm.y_mean)) / np.array(norm.y_std)).astype(np.float32)  # noqa: E731
    xt, yt, xv, yv = (mx.array(v) for v in (nx(X["train"]), ny(Y["train"]), nx(X["val"]), ny(Y["val"])))
    model = build_mlx(K)
    opt = optim.AdamW(learning_rate=lr, weight_decay=1e-4)
    vg = nn.value_and_grad(model, lambda m, x, y: mdn_nll_mlx(*m(x), y))
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    best, best_ep, bad, rows = np.inf, -1, 0, []
    for ep in range(epochs):
        perm = rng.permutation(xt.shape[0])
        tl = []
        for b in range(0, len(perm), batch):
            idx = mx.array(perm[b:b + batch])
            loss, g = vg(model, xt[idx], yt[idx])
            g, _gn = optim.clip_grad_norm(g, 1.0)
            opt.update(model, g)
            mx.eval(model.parameters(), opt.state, loss)
            tl.append(float(loss))
        vl = float(mdn_nll_mlx(*model(xv), yv))
        rows.append([ep, np.mean(tl), vl])
        if vl < best - 1e-5:
            best, best_ep, bad = vl, ep, 0
            np.savez(out / "checkpoints" / "shot_mdn.npz", **{k: np.array(v) for k, v in tree_flatten(model.parameters())})
        else:
            bad += 1
            if bad >= patience:
                break
    with open(out / "logs" / "shot_mdn_epochs.csv", "w") as fh:
        fh.write("epoch,train_nll,val_nll\n" + "".join(f"{r[0]},{r[1]:.6g},{r[2]:.6g}\n" for r in rows))
    (out / "checkpoints" / "shot_mdn_norm.json").write_text(json.dumps({**asdict(norm), "K": K}))
    return {"best_val_nll_normalised": best, "best_epoch": best_ep, "epochs_run": ep + 1,
            "n_train_contacts": int(len(X["train"])), "n_val_contacts": int(len(X["val"]))}


# ---------------------------------------------------------------- NumPy inference (rollouts)


def _gelu(x):
    from scipy.special import erf
    return 0.5 * x * (1 + erf(x / math.sqrt(2)))


class ShotModel:
    """NumPy forward pass of the trained network (identical maths to the MLX module)."""

    def __init__(self, ckpt_dir: Path):
        z = np.load(Path(ckpt_dir) / "shot_mdn.npz")
        self.W = {k: z[k].astype(np.float64) for k in z.files}
        meta = json.loads((Path(ckpt_dir) / "shot_mdn_norm.json").read_text())
        self.K = meta["K"]
        self.xm, self.xs = np.array(meta["x_mean"]), np.array(meta["x_std"])
        self.ym, self.ys = np.array(meta["y_mean"]), np.array(meta["y_std"])

    def raw(self, Xn: np.ndarray):
        W = self.W
        h = _gelu(Xn @ W["l1.weight"].T + W["l1.bias"])
        h = _gelu(h @ W["l2.weight"].T + W["l2.bias"])
        o = (h @ W["out.weight"].T + W["out.bias"]).reshape(-1, self.K, 7)
        return o[..., :3], np.clip(o[..., 3:6], -6, 3), o[..., 6]

    def predict(self, X: np.ndarray):
        """Raw features (n, 12) → means (n, K, 3) and sigmas (n, K, 3) in m/s (hitter frame), weights (n, K)."""
        mu, ls, lg = self.raw((X - self.xm) / self.xs)
        w = np.exp(lg - lg.max(1, keepdims=True))
        return mu * self.ys + self.ym, np.exp(ls) * self.ys, w / w.sum(1, keepdims=True)

    def nll(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Per-contact NLL (nats) of the true outgoing velocity, in m/s units."""
        mu, sig, w = self.predict(X)
        ll = (-0.5 * ((Y[:, None] - mu) / sig) ** 2 - np.log(sig) - 0.5 * math.log(2 * math.pi)).sum(-1)
        a = np.log(np.clip(w, 1e-12, None)) + ll
        m = a.max(1, keepdims=True)
        return -(m[:, 0] + np.log(np.exp(a - m).sum(1)))

    def chooser(self, first_mode_rank: int):
        """A shot chooser for world.continue_rally: first predicted contact uses the mode with the
        given weight rank (0 = highest); later contacts use the highest-weight mode. Means only."""
        def choose(ctx: ShotContext):
            f, s = contact_features(ctx)
            mu, _, w = self.predict(f[None])
            order = np.argsort(-w[0])
            k = order[first_mode_rank] if ctx.index == 0 else order[0]
            v = mu[0, k] * np.array([s, s, 1.0])
            land = first_landing(ctx.contact[None], v[None])["xy"][0]   # physics: where this shot would bounce
            return v, {"shot_mode": int(k), "mode_weight": float(w[0, k]),
                       "intended_bounce_xy": np.nan_to_num(land).round(3).tolist(),
                       "shot_class": f"learned mode, weight rank {first_mode_rank if ctx.index == 0 else 0}"}
        return choose
