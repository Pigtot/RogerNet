# Test whether training on short reconstructed gaps improves the existing half-second Transformer.
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from rogernet.acquisition.inventory import sha256_file
from rogernet.config import load_yaml, project_root
from rogernet.data.racketvision import RacketVisionSpec, load_racketvision
from rogernet.experiments.half_second import forecast_inputs
from rogernet.models.features import Normalizer
from rogernet.models.transformer import TransformerForecaster


def reconstruct_one(times, positions, visible, gap_limit=0.300):
    """Hide one interior measurement per history and recover it from its adjacent measured times.

    No future/movie targets, racket positions or candidate coordinate enter the estimate.
    Explicitly missing samples and padding on either side of a candidate prohibit a bridge.
    """
    times, positions, visible = (
        np.asarray(times),
        np.asarray(positions),
        np.asarray(visible, dtype=bool),
    )
    if not np.isfinite(gap_limit) or gap_limit <= 0:
        raise ValueError("The maximum bridge duration must be finite and positive.")
    if times.ndim != 2 or times.shape != visible.shape or positions.shape != (*times.shape, 2):
        raise ValueError("Expected batched times, x/y positions and visibility.")
    if not np.isfinite(times[visible]).all() or np.any(times[visible] > 1e-8):
        raise ValueError("All visible positions must have a finite time at or before issue.")
    filled = positions.copy()
    index = np.full(len(times), -1, dtype=int)
    # Prefer the newest eligible gap. Keep both the original first and last visible marks.
    for j in range(1, times.shape[1] - 1):
        before, middle, after = times[:, j - 1], times[:, j], times[:, j + 1]
        span = after - before
        use = (
            visible[:, j - 1 : j + 2].all(axis=1)
            & (before < middle)
            & (middle < after)
            & (after <= 1e-8)
            & (span <= gap_limit + 1e-9)
        )
        index[use] = j
    rows = np.flatnonzero(index >= 0)
    j = index[rows]
    if len(rows):
        weight = (times[rows, j] - times[rows, j - 1]) / (times[rows, j + 1] - times[rows, j - 1])
        filled[rows, j] = positions[rows, j - 1] + weight[:, None] * (
            positions[rows, j + 1] - positions[rows, j - 1]
        )
    return filled, index


def reconstruct_stats(pos, filled, row_index):
    rows = np.flatnonzero(row_index >= 0)
    if not len(rows):
        return {"eligible": 0}
    j = row_index[rows]
    e = np.linalg.norm(filled[rows, j] - pos[rows, j], axis=1)
    hold = np.linalg.norm(pos[rows, j - 1] - pos[rows, j], axis=1)
    return {
        "eligible": len(rows),
        "interpolation_mean_px": float(e.mean()),
        "interpolation_p95_px": float(np.quantile(e, 0.95)),
        "repeat_earlier_mean_px": float(hold.mean()),
    }


def run(out, gap_limit):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    root = project_root()
    release = root / "runs/half_ablation/features/no_racket"
    checkpoint = release / "checkpoints/transformer.pt"
    record = json.loads((release / "result.json").read_text())
    digest = sha256_file(checkpoint)
    if (
        digest != record["sha256"]
        or digest
        != json.loads(
            (root / "outputs/native-model/ball-only-release/half_second_metrics.json").read_text()
        )["checkpoint_sha256"]
    ):
        raise ValueError("Shipping specialist checkpoint mismatch.")
    norm = Normalizer(**json.loads((release / "normalizer.json").read_text()))
    spec = RacketVisionSpec(
        **load_yaml("configs/m2_racketvision_long.yaml")["window"], include_racket=True
    )
    h = spec.horizons_s.index(0.5)
    scale = torch.tensor(norm.target_scale)
    model = TransformerForecaster(1, **record["model_kwargs"]).eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))

    def save(name, value):
        (out / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")

    protocol = {
        "checkpoint": digest,
        "revision": record["revision"],
        "seed": 42,
        "max_bridge_s": gap_limit,
        "epochs": 8,
        "lr": 0.00025,
        "inputs": "Unmodified input at inference. During training replace at most one interior past mark by an estimate from its two past neighbours.",
        "primary": "Half-second mean pixel distance on original validation histories; normalized MSE checked on the same examples.",
        "eligibility": "At least 2% lower clean validation mean miss and MSE vs shipping; reconstructed-prefix mean miss may not worsen.",
        "control": "Same deterministic updates and loss on unmodified inputs. Interpolation candidate must also beat this control on clean validation pixel distance.",
        "test_access": "Only if the candidate passes validation.",
    }
    save("protocol.json", protocol)
    proof = {}

    def encode(split):
        data = load_racketvision(spec, splits=(split,))
        if data.provenance["revision"] != record["revision"]:
            raise ValueError("Unexpected data revision.")
        raw = data.windows[split]
        keep = raw["future_mask"][:, h]
        past = {k: v[keep] for k, v in raw.items() if k.startswith("prefix_")}
        past["prefix_racket_mask"] = np.zeros_like(past["prefix_racket_mask"])
        p = past["prefix_obs"]
        filled, ix = reconstruct_one(past["prefix_t"], p, past["prefix_mask"], gap_limit)

        def features(history):
            t = forecast_inputs(history, norm)
            with torch.inference_mode():
                z = torch.cat(
                    [
                        model.encode(x, m)
                        for x, m in zip(t["x"].split(256), t["mask"].split(256), strict=True)
                    ]
                )
            return z.clone(), t["anchor"]

        z, anchor = features(past)
        changed, anchor2 = features({**past, "prefix_obs": filled})
        assert torch.equal(anchor, anchor2)
        proof[split] = {
            **reconstruct_stats(p, filled, ix),
            "n": len(ix),
            "matches": len(set(raw["match_id"][keep])),
        }
        y = (
            torch.tensor(raw["future_true"][keep, h], dtype=torch.float32) - anchor.float()
        ) / scale
        return z, changed, torch.tensor(ix >= 0), y

    train = encode("train")
    val = encode("val")
    if not train[2].any() or not val[2].any():
        save(
            "results.json",
            {
                "data": proof,
                "passed_validation": False,
                "test_evaluated": False,
                "reason": "No eligible interpolation examples on one or both development splits.",
            },
        )
        return

    def scores(head, val):
        x, changed, eligible, y = val
        with torch.no_grad():
            error = head(x) - y
            return {
                "px": float(torch.linalg.vector_norm(error * scale, dim=-1).mean()),
                "mse": float(error.square().mean()),
                "reconstructed_px": float(
                    torch.linalg.vector_norm(
                        (head(changed[eligible]) - y[eligible]) * scale, dim=-1
                    ).mean()
                ),
            }

    baseline = scores(model.head, val)
    if abs(baseline["px"] - record["mean_miss_px"]) > 0.01:
        raise ValueError("Half-second validation baseline does not reproduce.")

    def train_head(augment):
        x, changed, _eligible, y = train
        head = copy.deepcopy(model.head)
        opt = torch.optim.Adam(head.parameters(), lr=0.00025)
        rng = torch.Generator().manual_seed(42)
        history = [baseline]
        best, best_at = copy.deepcopy(head), 0
        for epoch in range(1, 9):
            for ix in torch.randperm(len(x), generator=rng).split(256):
                clean = head(x[ix]) - y[ix]
                aug = head(changed[ix]) - y[ix] if augment else clean
                loss = (
                    torch.linalg.vector_norm(clean * scale, dim=-1).mean()
                    + torch.linalg.vector_norm(aug * scale, dim=-1).mean()
                ) / 2
                opt.zero_grad()
                loss.backward()
                opt.step()
            history.append(scores(head, val))
            if history[-1]["px"] < history[best_at]["px"]:
                best, best_at = copy.deepcopy(head), epoch
        return best, best_at, history

    _, ce, ch = train_head(False)
    candidate, ae, ah = train_head(True)
    v = ah[ae]
    passes = (
        v["px"] <= baseline["px"] * 0.98
        and v["mse"] <= baseline["mse"] * 0.98
        and v["reconstructed_px"] <= baseline["reconstructed_px"]
        and v["px"] < ch[ce]["px"]
    )
    result = {
        "data": proof,
        "baseline": baseline,
        "unmodified_control": {"epoch": ce, "scores": ch[ce], "history": ch},
        "interpolation_candidate": {"epoch": ae, "scores": v, "history": ah},
        "passed_validation": passes,
        "test_evaluated": False,
    }
    save("selection.json", result)
    if passes:
        test = encode("test")
        result.update(
            test_evaluated=True,
            test_baseline=scores(model.head, test),
            test_candidate=scores(candidate, test),
        )
        model.head.load_state_dict(candidate.state_dict())
        torch.save(model.state_dict(), out / "candidate.pt")
    save("results.json", result)
    print(
        "baseline",
        baseline,
        "control",
        ch[ce],
        "interpolation",
        v,
        "passed",
        passes,
        "data",
        proof,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--max-gap",
        type=float,
        default=0.400,
        help="Maximum total span between the two measured neighbors, in seconds.",
    )
    args = parser.parse_args()
    run(args.out, args.max_gap)
