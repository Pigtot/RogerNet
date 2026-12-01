# ------------------------------------------------------------
# schema.py — the SAVED joint rally forecast (one JSON file) and the separately saved truth.
#
# Rule: predict → save → (only then) reveal truth → render. The renderer reads these files and
# nothing else, so a figure can never quietly change, repair or invent a trajectory.
#
#   forecast.json   cutoff + timestamps, player identities, coordinate frames + units,
#                   observed prefix (what the forecaster saw), K candidate futures (each a
#                   complete, coupled future for Player A, Player B, the ball and the events),
#                   weights or "unweighted", seed, model/checkpoint + input identifiers,
#                   provenance of every quantity, uncertainty notes, consistency flags.
#   truth.json      held-out future (synthetic: simulated truth), written AFTER forecast.json,
#                   carrying the forecast's SHA-256 so it is provably attached to that forecast.
#
# Provenance vocabulary (brief): observed, detected, reconstructed, predicted, simulated,
# unavailable. Arrays are stored as lists (None = missing), rounded to 0.1 mm.
# ------------------------------------------------------------

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = "rogernet.rally_forecast/v1"
PROVENANCE = ("observed", "detected", "reconstructed", "predicted", "simulated", "unavailable")

COURT_FRAME = {
    "name": "court",
    "units": "metres (positions), seconds (time)",
    "origin": "centre of the net on the ground",
    "axes": "x along the court (baselines at ±11.885 m), y across (singles lines ±4.115 m), z up",
    "note": "players are ground points (x, y); the ball is its centre (x, y, z)",
}
PLAYER_INFO = {"A": {"label": "Player A", "half": "near (x < 0)"},
               "B": {"label": "Player B", "half": "far (x > 0)"}}


def arr(a: np.ndarray | None, nd: int = 4) -> list | None:
    """NumPy → JSON list with NaN → None (missing stays missing)."""
    if a is None:
        return None
    a = np.asarray(a, float)
    if a.ndim == 0:
        return None if np.isnan(a) else round(float(a), nd)
    if a.ndim == 1:
        return [None if np.isnan(x) else round(float(x), nd) for x in a]
    return [None if np.isnan(row).any() else [round(float(x), nd) for x in row] for row in a]


def unarr(x: list | None, width: int | None = None) -> np.ndarray:
    """JSON list → NumPy with None → NaN."""
    if x is None:
        return np.array([])
    if width is None:
        return np.array([np.nan if v is None else v for v in x], float)
    return np.array([[np.nan] * width if v is None else v for v in x], float).reshape(-1, width)


def _clean(o):
    """Make events / dicts JSON-safe (NumPy → Python, floats rounded)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, np.floating | float):
        return None if np.isnan(o) else round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, obj: dict) -> str:
    """Deterministic JSON (sorted keys, fixed indentation). Returns the file's SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_clean(obj), indent=1, sort_keys=True) + "\n")
    tmp.replace(path)          # atomic: a reader never sees half a file
    return sha256_of(path)


def validate(fc: dict) -> list[str]:
    """Problems with a forecast dict (empty list = valid)."""
    errs = []
    for key in ("schema", "scenario_id", "random_seed", "cutoff_s", "coordinate_frames", "players",
                "observed", "candidates", "model", "inputs", "quantities", "display_rule"):
        if key not in fc:
            errs.append(f"missing key {key}")
    if fc.get("schema") != SCHEMA:
        errs.append(f"schema is {fc.get('schema')}, expected {SCHEMA}")
    for q, info in fc.get("quantities", {}).items():
        for role, prov in info.get("provenance", {}).items():
            if prov.split(" ")[0] not in PROVENANCE:
                errs.append(f"{q}.{role}: provenance '{prov}' not in {PROVENANCE}")
    cut = fc.get("cutoff_s", 0.0)
    for c in fc.get("candidates", []):
        t = np.asarray(c.get("t", []), float)
        if len(t) and t[0] < cut - 1e-6:
            errs.append(f"candidate {c.get('id')}: forecast starts before the cutoff")
        for k in ("ball", "A", "B"):
            if k in c and c[k] is not None and len(c[k]) != len(t):
                errs.append(f"candidate {c.get('id')}: {k} has {len(c[k])} samples, t has {len(t)}")
        w = c.get("weight")
        if w is not None and c.get("weight_kind", "").startswith("unweighted"):
            errs.append(f"candidate {c.get('id')}: has a weight but is labelled unweighted")
    obs_t = np.asarray(fc.get("observed", {}).get("t", []), float)
    if len(obs_t) and obs_t.max() > cut + 1e-6:
        errs.append("observed prefix contains samples after the cutoff (causality)")
    return errs


def save_forecast(path: Path, fc: dict) -> str:
    errs = validate(fc)
    if errs:
        raise ValueError("invalid forecast: " + "; ".join(errs))
    return write_json(path, fc)


def save_truth(path: Path, forecast_path: Path, truth: dict) -> str:
    """Write the held-out future AFTER the forecast exists; bind it to the forecast's hash."""
    forecast_path = Path(forecast_path)
    if not forecast_path.exists():
        raise FileNotFoundError("save the forecast before revealing the truth")
    return write_json(path, {**truth, "forecast_sha256": sha256_of(forecast_path),
                             "note": "revealed after the forecast was saved; never used by the forecaster"})


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def load_pair(forecast_path: Path, truth_path: Path | None = None) -> tuple[dict, dict | None]:
    """Load a forecast (+ truth if present) and check they belong together."""
    fc = load(forecast_path)
    errs = validate(fc)
    if errs:
        raise ValueError("invalid forecast: " + "; ".join(errs))
    truth = None
    if truth_path is not None and Path(truth_path).exists():
        truth = load(truth_path)
        if truth.get("forecast_sha256") != sha256_of(forecast_path):
            raise ValueError("truth.json was written for a different forecast.json")
    return fc, truth
