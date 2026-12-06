# Test whether causal player positions improve three-second ball placement on raw match footage.
from __future__ import annotations

import argparse
import json
import pickle

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor

from rogernet.acquisition.inventory import sha256_file
from rogernet.data.dense_openings import ROOT, SIZE
from rogernet.data.player_ball_context import BALL_CHANNELS, OUT, STEPS, cache
from rogernet.evaluation.ball_tracking import HELD_OUT
from rogernet.models.time_series import InvertedTransformer

FAMILIES = ("Transformer", "Extra Trees")
RADIUS = float(np.linalg.norm(SIZE) * 0.01)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def dataset(part):
    meta = json.loads((OUT / "sources.json").read_text())
    names = meta["parts"][part]
    chunks = []
    for n in names:
        with np.load(OUT / "features" / (n + ".npz")) as f:
            chunks.append(
                {
                    **{k: f[k] for k in ("tick", "x", "old", "y", "sides", "track")},
                    "group": np.repeat(str(f["group"]), len(f["tick"])),
                    "movie": np.repeat(n, len(f["tick"])),
                }
            )
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def train_indices(d):
    # Repeated visible labels from one long rally cannot dominate the experiment.
    ok = np.isfinite(d["y"]).all(1)
    take = []
    for m in np.unique(d["movie"]):
        ix = np.flatnonzero((d["movie"] == m) & ok)
        if len(ix) > 80:
            ix = ix[np.linspace(0, len(ix) - 1, 80).round().astype(int)]
        take.extend(ix)
    return np.asarray(take)


def distance(p, y):
    return np.linalg.norm((p - y) * SIZE, axis=-1)


def features(d, players):
    x = d["x"].copy()
    if not players:
        x[:, :, BALL_CHANNELS:] = 0
    return x


def transformer(channels):
    return InvertedTransformer(
        1, prefix_steps=STEPS, input_features=channels, position_dims=2, d_model=32, heads=4, ff=64
    )


def table(x):
    # Match current positions with snapshots in time and a local average of each feature.
    return np.concatenate(
        [x[:, [0, 3, 6, 9, 12, 14]].reshape(len(x), -1), x[:, -4:].mean(1), x[:, -9:].mean(1)],
        axis=1,
    )


def predict_net(net, x):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(b)[:, 0] for b in torch.from_numpy(x).split(168)]).numpy()


def train(tr, va, out):
    trix = train_indices(tr)
    vaix = np.flatnonzero(np.isfinite(va["y"]).all(1))
    # Model outputs are corrections in units of roughly 220 source pixels along each axis.
    unit = (220 / SIZE).astype(np.float32)
    y = (tr["y"][trix] - tr["old"][trix]) / unit
    torch.set_num_threads(4)
    fits = {}
    for players, name in [(False, "ball"), (True, "players")]:
        a, b = features(tr, players)[trix], features(va, players)[vaix]
        torch.manual_seed(77)
        net = transformer(a.shape[-1])
        net_file = out / (name + ".pt")
        opt = torch.optim.AdamW(net.parameters(), lr=0.0008, weight_decay=0.001)
        X, Y = torch.from_numpy(a), torch.from_numpy(y)
        log = []
        epochs = 0
        best = np.inf
        for e in range(1, 25):
            net.train()
            for ix in torch.randperm(len(X)).split(128):
                p = net(X[ix])[:, 0]
                loss = torch.sqrt(torch.sum((p - Y[ix]) ** 2, dim=1) + 0.075**2).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
                opt.step()
            miss = float(
                distance(va["old"][vaix] + predict_net(net, b) * unit, va["y"][vaix]).mean()
            )
            log.append(miss)
            if miss < best - 0.01:
                best = miss
                epochs = e
                torch.save(net.state_dict(), net_file)
            if e - epochs >= 5:
                break
        print(name, "network", epochs, "validation", round(best, 1), flush=True)
        trees = ExtraTreesRegressor(
            n_estimators=112, min_samples_leaf=10, max_features=0.60, n_jobs=4, random_state=77
        )
        trees.fit(table(a), y)
        tree_file = out / (name + ".pkl")
        tree_file.write_bytes(pickle.dumps(trees))
        fits[name] = {
            "validation_full_correction_px": log,
            "epoch": epochs,
            "tree_sha256": sha256_file(tree_file),
            "net_sha256": sha256_file(net_file),
        }
    return {
        "fits": fits,
        "seed": 77,
        "train_targets_after_cap": len(trix),
        "train_visible_issues": int(np.isfinite(tr["y"]).all(1).sum()),
        "train_movies_with_targets": len(set(tr["movie"][trix])),
        "unit": unit.tolist(),
    }


def estimates(d, fit, out):
    allp = {}
    for players, name in [(False, "ball"), (True, "players")]:
        x = features(d, players)
        net = transformer(x.shape[-1])
        net.load_state_dict(torch.load(out / (name + ".pt"), weights_only=True))
        with (out / (name + ".pkl")).open("rb") as f:
            model = pickle.load(f)
        unit = np.array(fit["unit"])
        allp[name] = {
            FAMILIES[0]: d["old"] + predict_net(net, x) * unit,
            FAMILIES[1]: d["old"] + model.predict(table(x)) * unit,
        }
    return allp


def select(d, allp):
    ok = np.isfinite(d["y"]).all(1)
    result = {}
    for name, models in allp.items():
        opts = {}
        for family, v in models.items():
            grid = []
            for w in [0, 0.25, 0.50, 0.75, 1]:
                yhat = d["old"] + w * (v - d["old"])
                grid.append([w, float(distance(yhat[ok], d["y"][ok]).mean())])
            weight, m = min(grid, key=lambda r: r[1])
            opts[family] = {"weight": weight, "mean_px": m, "grid": grid}
        result[name] = {"best": min(opts, key=lambda f: opts[f]["mean_px"]), "models": opts}
    return result


def apply(d, allp, which):
    best = which["players"]["best"]

    def blend(kind, family):
        weight = which[kind]["models"][family]["weight"]
        return d["old"] + weight * (allp[kind][family] - d["old"])

    return {
        "Installed": d["old"],
        "Ball only": blend("ball", which["ball"]["best"]),
        "Same family without players": blend("ball", best),
        "With players": blend("players", best),
    }


def metrics(d, allp, allowed=None):
    chosen = (
        np.array([g in allowed for g in d["group"]])
        if allowed is not None
        else np.ones(len(d["x"]), bool)
    )
    ok = np.isfinite(d["y"]).all(1) & chosen
    pair = (
        (d["movie"][1:] == d["movie"][:-1])
        & (np.diff(d["tick"]) == 1)
        & (d["track"][1:] == d["track"][:-1])
        & chosen[:-1]
        & chosen[1:]
    )
    stat = {}
    for name, p in allp.items():
        e = distance(p[ok], d["y"][ok])
        v = distance(p[1:][pair], p[:-1][pair])
        stat[name] = {
            "mean_px": float(e.mean()),
            "median_px": float(np.median(e)),
            "p90_px": float(np.quantile(e, 0.9)),
            "strict_hits": int(sum(e <= RADIUS)),
            "mean_revision_px": float(v.mean()),
            "p90_revision_px": float(np.quantile(v, 0.9)),
        }
    groups = sorted(set(d["group"][ok]))
    gs = {}
    for g in groups:
        keep = (d["group"] == g) & ok
        gs[str(g)] = {k: float(distance(p[keep], d["y"][keep]).mean()) for k, p in allp.items()}
    rng = np.random.default_rng(83)
    ci = {}
    for name in ("Installed", "Ball only", "Same family without players"):
        delta = np.array([s["With players"] - s[name] for s in gs.values()])
        ci[name] = {
            "equal_group_mean": float(delta.mean()),
            "bootstrap_95": np.quantile(
                rng.choice(delta, (4000, len(delta)), replace=True).mean(1), [0.025, 0.975]
            ).tolist(),
        }
    a, b, c, k = (
        stat[n] for n in ("Installed", "Ball only", "Same family without players", "With players")
    )
    gates = {
        "five_percent_vs_installed": k["mean_px"] <= 0.95 * a["mean_px"],
        "two_percent_vs_ball_only": k["mean_px"] <= 0.98 * b["mean_px"],
        "same_family_advantage": k["mean_px"] < c["mean_px"],
        "strict_hits": k["strict_hits"] >= a["strict_hits"],
        "p90_error": k["p90_px"] <= a["p90_px"],
        "p90_revision": k["p90_revision_px"] <= 1.05 * a["p90_revision_px"],
    }
    byside = {}
    for count in (0, 1, 2):
        ss = ok & (d["sides"].sum(1) == count)
        byside[str(count)] = {
            n: float(distance(p[ss], d["y"][ss]).mean()) if ss.any() else None
            for n, p in allp.items()
        }
        byside[str(count)]["targets"] = int(ss.sum())
    return {
        "issued": int(chosen.sum()),
        "direct_targets": int(ok.sum()),
        "consecutive_pairs": int(pair.sum()),
        "groups": len(groups),
        "movie_count": len(set(d["movie"][chosen])),
        "scores": stat,
        "gates": gates,
        "pass": all(gates.values()),
        "group_differences": ci,
        "groups_mean": gs,
        "players_seen_at_issue": byside,
    }


def save(part, d, allp):
    keys = ("tick", "group", "movie", "old", "y", "track", "sides")
    np.savez_compressed(OUT / "study" / (part + "-issued.npz"), **{k: d[k] for k in keys}, **allp)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "fit", "score"])
    p.add_argument("--parts", nargs="+", default=["train", "val"])
    a = p.parse_args()
    out = OUT / "study"
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == "prepare":
        print("Cached", cache(a.parts), flush=True)
        return
    if a.stage == "fit":
        tr, va = dataset("train"), dataset("val")
        fit = train(tr, va, out)
        write(out / "fit.json", fit)
        pr = estimates(va, fit, out)
        freeze = {
            "choice": select(va, pr),
            "fit_sha256": sha256_file(out / "fit.json"),
            "source_sha256": sha256_file(OUT / "sources.json"),
            "protocol_sha256": sha256_file(
                ROOT / "docs/benchmarks/player-ball-context-protocol.json"
            ),
        }
        write(out / "freeze.json", freeze)
        pv = apply(va, pr, freeze["choice"])
        save("val", va, pv)
        write(out / "val.json", metrics(va, pv))
        print("Frozen", {k: v["best"] for k, v in freeze["choice"].items()}, flush=True)
        return
    fr = json.loads((out / "freeze.json").read_text())
    fit = json.loads((out / "fit.json").read_text())
    assert (
        fr["fit_sha256"] == sha256_file(out / "fit.json")
        and fr["source_sha256"] == sha256_file(OUT / "sources.json")
        and fr["protocol_sha256"]
        == sha256_file(ROOT / "docs/benchmarks/player-ball-context-protocol.json")
    )
    for kind in ("ball", "players"):
        for suf, k in [(".pt", "net_sha256"), (".pkl", "tree_sha256")]:
            assert sha256_file(out / (kind + suf)) == fit["fits"][kind][k]
    res = {"freeze": fr, "fit": fit, "val": json.loads((out / "val.json").read_text())}
    for part in ("test", "atp"):
        d = dataset(part)
        pr = apply(d, estimates(d, fit, out), fr["choice"])
        save(part, d, pr)
        res[part] = metrics(d, pr)
        if part == "atp":
            res["atp8"] = metrics(d, pr, HELD_OUT)
    res["deployable_evidence"] = all(res[k]["pass"] for k in ("val", "test", "atp8"))
    write(out / "results.json", res)
    print(
        {
            k: [round(s["mean_px"], 1) for s in res[k]["scores"].values()]
            for k in ("val", "test", "atp", "atp8")
        }
    )


if __name__ == "__main__":
    main()
