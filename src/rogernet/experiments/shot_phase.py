# Fit and evaluate three-second endpoint corrections using motion and detected strike timing.
import argparse
import json
import pickle

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor

from rogernet.acquisition.inventory import sha256_file
from rogernet.data.shot_phase import BALL_CHANNELS, DIAG, OUT, ROOT, STEPS, prepare
from rogernet.models.time_series import InvertedTransformer

DIRECTORY = OUT / "fit"
PROTOCOL = ROOT / "docs/benchmarks/shot-phase-protocol.json"
BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)
INPUTS = {"ball": BALL_CHANNELS, "strike": 44}
UNIT = 0.12 / DIAG
SEED = 713


def load(part):
    with np.load(OUT / (part + ".npz")) as data:
        return {key: data[key] for key in data.files}


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def subset(data, mask):
    return {key: value[mask] for key, value in data.items()}


def network(channels):
    return InvertedTransformer(
        1, prefix_steps=STEPS, input_features=channels, position_dims=2, d_model=32, heads=4, ff=64
    )


def validation_error(positions, records):
    errors = np.linalg.norm((positions - records["y"]) * DIAG, axis=1)
    return float(
        np.mean([np.mean(errors[records["source"] == source]) for source in ("coords", "rv")])
    )


def choose_blend(correction, records):
    return min(
        (validation_error(records["old"] + blend * correction, records), blend) for blend in BLENDS
    )


def source_weights(records):
    weights = np.ones(len(records["y"]))
    for source in np.unique(records["source"]):
        which = records["source"] == source
        weights[which] /= which.sum()
    return weights / weights.mean()


def fit():
    DIRECTORY.mkdir(exist_ok=True, parents=True)
    train = load("train")
    train = subset(train, np.isfinite(train["y"]).all(1))
    val = load("val")
    val = subset(val, val["first"] & np.isfinite(val["y"]).all(1))
    targets = ((train["y"] - train["old"]) / UNIT).astype(np.float32)
    weights = source_weights(train)
    torch.set_num_threads(4)
    freeze = {
        "protocol_sha": sha256_file(PROTOCOL),
        "train_sha": sha256_file(OUT / "train.npz"),
        "val_sha": sha256_file(OUT / "val.npz"),
        "training_rows": len(targets),
        "train_median": np.median(train["y"], axis=0).tolist(),
        "choices": {},
    }
    for name, channels in INPUTS.items():
        x = np.ascontiguousarray(train["x"][:, :, :channels])
        vx = np.ascontiguousarray(val["x"][:, :, :channels])
        trees = ExtraTreesRegressor(
            n_estimators=120, min_samples_leaf=6, max_features=0.65, n_jobs=4, random_state=SEED
        )
        trees.fit(x.reshape(len(x), -1), targets, sample_weight=weights)
        tree_error, tree_blend = choose_blend(trees.predict(vx.reshape(len(vx), -1)) * UNIT, val)
        tree_file = DIRECTORY / (name + ".pkl")
        tree_file.write_bytes(pickle.dumps(trees))
        tree_choice = {
            "family": "Extra Trees",
            "blend": tree_blend,
            "error": tree_error,
            "file": tree_file.name,
            "sha": sha256_file(tree_file),
        }
        torch.manual_seed(SEED)
        net = network(channels)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.001)
        tx, ty, tw = (
            torch.from_numpy(x),
            torch.from_numpy(targets),
            torch.tensor(weights, dtype=torch.float32),
        )
        best_error = np.inf
        net_file = DIRECTORY / (name + ".pt")
        log = []
        for epoch in range(1, 25):
            net.train()
            for idx in torch.randperm(len(tx)).split(128):
                residual = net(tx[idx])[:, 0] - ty[idx]
                loss = (torch.sqrt(residual.square().sum(1) + 0.05**2) * tw[idx]).mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
            net.eval()
            with torch.no_grad():
                pred = net(torch.from_numpy(vx))[:, 0].numpy() * UNIT
            error, blend = choose_blend(pred, val)
            log.append({"epoch": epoch, "error": error, "blend": blend})
            if error < best_error:
                best_error = error
                torch.save(net.state_dict(), net_file)
                net_choice = {
                    "family": "Transformer",
                    "blend": blend,
                    "epoch": epoch,
                    "error": error,
                    "file": net_file.name,
                }
        net_choice["sha"] = sha256_file(net_file)
        freeze["choices"][name] = {
            "selected": min([tree_choice, net_choice], key=lambda item: item["error"]),
            "trees": tree_choice,
            "transformer": net_choice,
            "epochs": log,
        }
        print(name, freeze["choices"][name]["selected"], flush=True)
    write_json(DIRECTORY / "frozen.json", freeze)


def predict(data, name, selected):
    channels = INPUTS[name]
    x = np.ascontiguousarray(data["x"][:, :, :channels])
    file = DIRECTORY / selected["file"]
    assert sha256_file(file) == selected["sha"]
    if selected["family"] == "Extra Trees":
        model = pickle.loads(file.read_bytes())
        correction = model.predict(x.reshape(len(x), -1))
    else:
        net = network(channels)
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        net.eval()
        with torch.no_grad():
            correction = torch.cat(
                [net(batch)[:, 0] for batch in torch.from_numpy(x).split(128)]
            ).numpy()
    return data["old"] + selected["blend"] * UNIT * correction


def metrics(truth, positions, size):
    miss = np.linalg.norm((positions - truth) * size, axis=1)
    return {
        "mean_px": float(miss.mean()),
        "p90_px": float(np.quantile(miss, 0.9)),
        "tight_hits": int(np.sum(miss <= np.linalg.norm(size) * 0.01)),
    }


def evaluate():
    frozen = json.loads((DIRECTORY / "frozen.json").read_text())
    assert frozen["protocol_sha"] == sha256_file(PROTOCOL)
    for part in ["train", "val"]:
        assert frozen[part + "_sha"] == sha256_file(OUT / (part + ".npz"))
    torch.set_num_threads(4)
    report = {"frozen_sha": sha256_file(DIRECTORY / "frozen.json"), "panels": {}}
    for part in ["val", "test", "atp"]:
        all_rows = load(part)
        for source in np.unique(all_rows["source"]):
            first = (all_rows["source"] == source) & all_rows["first"]
            data = subset(all_rows, first & np.isfinite(all_rows["y"]).all(1))
            size = (
                np.array([1280, 720])
                if source in ("coords", "tracknet")
                else np.array([1920, 1080])
            )
            positions = {
                "installed": data["old"],
                "repeat_last": data["last"],
                "train_median": np.tile(frozen["train_median"], (len(data["y"]), 1)),
            }
            for name in INPUTS:
                positions[name] = predict(data, name, frozen["choices"][name]["selected"])
            result = {k: metrics(data["y"], v, size) for k, v in positions.items()}
            candidate, baseline, control = result["strike"], result["installed"], result["ball"]
            passes = (
                candidate["mean_px"] <= 0.95 * baseline["mean_px"]
                and candidate["mean_px"] < control["mean_px"]
                and candidate["tight_hits"] >= baseline["tight_hits"]
                and candidate["p90_px"] <= 1.05 * baseline["p90_px"]
            )
            panel = f"{part}_{source}"
            report["panels"][panel] = {
                "issued_strikes": int(first.sum()),
                "scored": len(data["y"]),
                "groups": len(set(data["group"])),
                "scores": result,
                "passes": bool(passes),
            }
            np.savez_compressed(
                DIRECTORY / (panel + "-predictions.npz"),
                **positions,
                y=data["y"],
                tick=data["tick"],
                name=data["name"],
                contact=data["contact"],
                future=data["future"],
                group=data["group"],
            )
            print(panel, len(data["y"]), result, flush=True)
    report["passed_all"] = all(v["passes"] for v in report["panels"].values())
    write_json(ROOT / "docs/benchmarks/shot-phase-results.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit", "score"])
    if parser.parse_args().stage == "fit":
        fit()
    else:
        prepare(["test", "atp"])
        evaluate()
