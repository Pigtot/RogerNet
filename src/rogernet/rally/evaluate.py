# ------------------------------------------------------------
# evaluate.py — how good are joint rally forecasts? (scored against simulated truth)
#
# Words:
#   error e_k(h)    straight-line distance (m) between candidate k and the truth at horizon h
#   ADE@h / FDE@h   average error over all steps up to h / error exactly at h
#   single forecast the candidate with the highest MODEL weight (or the only one if K = 1);
#                   for unweighted procedural scenarios: the average over scenarios
#   joint best-of-K pick ONE candidate index k* per window (smallest error averaged over A, B and
#                   ball up to h), then report every agent with that SAME k* — never a different
#                   candidate per agent. K is fixed and reported.
#   NLL             negative log-likelihood of the true future under the model's mixture of
#                   Gaussians (nats per agent-step, metres): lower = the model put more probability
#                   on what happened. Only for models that output weights + spreads.
#   calibration     (a) mode weights: when the model says its top mode has weight 0.7, is that
#                   mode the best one ~70% of the time? (reliability + expected calibration error)
#                   (b) spread: does the truth fall inside the top mode's 50% / 90% circle that often?
#   contact split   windows with NO true racket contact before h vs windows crossing ≥ 1 contact
# Confidence intervals: cluster bootstrap over whole rallies (windows of one rally are not
# independent).
# ------------------------------------------------------------

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from rogernet.evaluation.metrics import cluster_bootstrap_mean
from rogernet.rally.dataset import AGENTS, DIMS


def errors(pred: dict[str, np.ndarray], w: dict) -> dict[str, np.ndarray]:
    """{agent: (W, K, H)} distances to the truth."""
    return {k: np.linalg.norm(pred[k] - w[f"fut_{k}_true"][:, None], axis=-1) for k in AGENTS}


def choose_single(err: dict, weights: np.ndarray | None) -> dict[str, np.ndarray]:
    """(W, H) error of the single forecast (top model weight; mean over unweighted candidates)."""
    if weights is None:
        return {k: e.mean(axis=1) for k, e in err.items()}
    top = weights.argmax(axis=1)
    return {k: e[np.arange(len(top)), top] for k, e in err.items()}


def joint_best(err: dict, hi: int) -> np.ndarray:
    """k* per window: smallest mean-over-agents ADE up to step hi. SAME index for every agent."""
    score = sum(e[:, :, : hi + 1].mean(axis=2) for e in err.values()) / len(err)
    return score.argmin(axis=1)


def mixture_nll(pred: dict, sigma: dict, weights: np.ndarray, w: dict, hi: int) -> np.ndarray:
    """(W,) NLL per agent-step (nats, metres) of the TRUE future up to step hi."""
    ll = 0.0
    for k in AGENTS:
        d = DIMS[k]
        se = ((pred[k][:, :, : hi + 1] - w[f"fut_{k}_true"][:, None, : hi + 1]) ** 2).sum(-1)
        s = sigma[k][:, :, : hi + 1]
        ll = ll + (-0.5 * se / s**2 - d * np.log(s) - 0.5 * d * np.log(2 * np.pi)).sum(-1)
    logpi = np.log(np.clip(weights, 1e-12, None))
    a = logpi + ll
    m = a.max(axis=1, keepdims=True)
    lse = (m + np.log(np.exp(a - m).sum(axis=1, keepdims=True)))[:, 0]
    return -lse / ((hi + 1) * len(AGENTS))


def weight_calibration(weights: np.ndarray, best_k: np.ndarray, bins: int = 10) -> dict:
    """Reliability of the top mode weight vs how often the top mode is the joint best mode."""
    top = weights.argmax(1)
    conf = weights.max(1)
    hit = (top == best_k).astype(float)
    edges = np.linspace(1 / weights.shape[1], 1.0, bins + 1)
    rows, ece = [], 0.0
    for i in range(bins):
        m = (conf >= edges[i]) & ((conf < edges[i + 1]) | (i == bins - 1))
        if m.sum():
            rows.append([float(edges[i]), float(edges[i + 1]), int(m.sum()), float(conf[m].mean()), float(hit[m].mean())])
            ece += m.mean() * abs(conf[m].mean() - hit[m].mean())
    return {"bins": rows, "ece": float(ece), "mean_top_weight": float(conf.mean()), "top_is_best_rate": float(hit.mean())}


def spread_coverage(err: dict, sigma: dict, weights: np.ndarray, hi: int, levels=(0.5, 0.9)) -> dict:
    """Fraction of windows whose truth lies inside the TOP mode's level-circle at step hi."""
    top = weights.argmax(1)
    out = {}
    for k in AGENTS:
        e = err[k][np.arange(len(top)), top, hi]
        s = sigma[k][np.arange(len(top)), top, hi]
        out[k] = {f"{lv:.0%}": float((e <= s * np.sqrt(chi2.ppf(lv, DIMS[k]))).mean()) for lv in levels}
    return out


def summarize(name: str, pred: dict, w: dict, fps: float, horizons_s, *, weights=None, sigma=None,
              n_boot: int = 500, seed: int = 0, subset: np.ndarray | None = None) -> tuple[list, dict]:
    """Rows for metrics.csv + a dict for metrics.json. `subset` = window indices to score."""
    if subset is not None:
        pred = {k: v[subset] for k, v in pred.items()}
        w = {k: v[subset] for k, v in w.items()}
        weights = None if weights is None else weights[subset]
        sigma = None if sigma is None else {k: v[subset] for k, v in sigma.items()}
    err = errors(pred, w)
    K = next(iter(pred.values())).shape[1]
    single = choose_single(err, weights)
    rows, js = [], {"K": int(K), "n_windows": int(len(w["rally"])), "n_rallies": int(len(np.unique(w["rally"])))}
    for j, hs in enumerate(horizons_s):
        hi = round(hs * fps) - 1
        kstar = joint_best(err, hi)
        crosses = w["contacts_within"][:, j] > 0
        for k in AGENTS:
            for kind, e in (("single", single[k]), (f"joint best-of-{K}", err[k][np.arange(len(kstar)), kstar])):
                if kind.startswith("joint") and K == 1:
                    continue
                ade, fde = e[:, : hi + 1].mean(1), e[:, hi]
                for split, m in (("all", np.ones(len(ade), bool)), ("no contact before h", ~crosses),
                                 ("crosses ≥1 contact", crosses)):
                    if m.sum() < 5:
                        continue
                    a = cluster_bootstrap_mean(ade[m], w["rally"][m], n_boot, seed)
                    f = cluster_bootstrap_mean(fde[m], w["rally"][m], n_boot, seed)
                    rows.append([name, kind, k, hs, split, *(f"{v:.4f}" for v in a), *(f"{v:.4f}" for v in f),
                                 int(m.sum()), len(np.unique(w["rally"][m]))])
                    js.setdefault(f"{kind}|{split}", {}).setdefault(k, {})[f"ADE@{hs}"] = a[0]
                    js[f"{kind}|{split}"][k][f"FDE@{hs}"] = f[0]
        if weights is not None and sigma is not None:
            nll = mixture_nll(pred, sigma, weights, w, hi)
            js.setdefault("nll_nats_per_agent_step", {})[f"@{hs}"] = cluster_bootstrap_mean(nll, w["rally"], n_boot, seed)
            js.setdefault("spread_coverage_top_mode", {})[f"@{hs}"] = spread_coverage(err, sigma, weights, hi)
            if K > 1:
                js.setdefault("weight_calibration", {})[f"@{hs}"] = weight_calibration(weights, kstar)
    return rows, js


def curves(name: str, pred: dict, w: dict, fps: float, weights=None) -> list:
    """Mean error by horizon step, per agent: single forecast and joint best-of-K at the full horizon."""
    err = errors(pred, w)
    K = next(iter(pred.values())).shape[1]
    single = choose_single(err, weights)
    H = next(iter(err.values())).shape[2]
    kstar = joint_best(err, H - 1)
    rows = []
    for k in AGENTS:
        best = err[k][np.arange(len(kstar)), kstar]
        for h in range(H):
            rows.append([name, k, f"{(h + 1) / fps:.3f}", f"{single[k][:, h].mean():.4f}",
                         f"{best[:, h].mean():.4f}" if K > 1 else ""])
    return rows


def consistency_rates(pred: dict, w: dict, fps: float, weights=None, max_speed=9.0, max_ball=80.0) -> dict:
    """Share of single forecasts with impossible motion (flags, not repairs)."""
    top = np.zeros(len(w["rally"]), int) if weights is None else weights.argmax(1)
    out = {}
    for k in AGENTS:
        p = pred[k][np.arange(len(top)), top]                       # (W, H, d)
        v = np.linalg.norm(np.diff(p, axis=1), axis=-1) * fps
        lim = max_ball if k == "ball" else max_speed
        out[k] = {"limit_m_s": lim, "share_windows_flagged": float((v > lim).any(axis=1).mean())}
    return out
