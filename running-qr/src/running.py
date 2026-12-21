"""Data handling and the two running models."""
import csv
import json

import numpy as np

from linalg_qr import lstsq_qr

SEG_M = 100.0
PACE_MIN, PACE_MAX = 180, 540     # keep 3:00 to 9:00 per km
GRADE_MAX = 0.15


def load_best_efforts(path, column="time_clean_s"):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    D = np.array([float(r["distance_m"]) for r in rows])
    T = np.array([float(r[column]) for r in rows])
    return D, T, [r["label"] for r in rows]


def load_runs(path):
    with open(path) as f:
        return json.load(f)["runs"]


def segment_run(run, seg_m=SEG_M):
    """Cut a run into seg_m segments by linear interpolation. Returns grade (fraction), pace (s/km)."""
    d = np.asarray(run["distance"], float)
    t = np.asarray(run["time"], float)
    z = np.asarray(run["altitude"], float)
    edges = np.arange(0.0, d[-1] + 1e-9, seg_m)
    te, ze = np.interp(edges, d, t), np.interp(edges, d, z)
    return np.diff(ze) / seg_m, np.diff(te) / (seg_m / 1000.0)


def fit_riegel(D, T):
    """ln T = ln a + b ln D, solved with Householder QR."""
    A = np.column_stack([np.ones_like(D), np.log(D)])
    x, se, rnorm = lstsq_qr(A, np.log(T))
    return {"a": float(np.exp(x[0])), "b": float(x[1]), "se_b": float(se[1]), "resid_norm": rnorm}


def grade_design(runs, seg_m=SEG_M):
    G, P, R = [], [], []
    for k, run in enumerate(runs):
        g, p = segment_run(run, seg_m)
        G.append(g); P.append(p); R.append(np.full(len(g), k))
    g, p, rid = map(np.concatenate, (G, P, R))
    keep = (p > PACE_MIN) & (p < PACE_MAX) & (np.abs(g) < GRADE_MAX)
    g, p, rid = g[keep], p[keep], rid[keep]
    K = len(runs)
    A = np.column_stack([(rid == k).astype(float) for k in range(K)] + [g])
    return A, p, g, rid


def fit_grade(runs, seg_m=SEG_M):
    """pace_i = a_run + beta * grade_i, one intercept per run."""
    A, p, g, rid = grade_design(runs, seg_m)
    x, se, _ = lstsq_qr(A, p)
    K = A.shape[1] - 1
    return {"beta": float(x[K]), "se_beta": float(se[K]), "n_segments": int(len(p)),
            "intercepts": [float(v) for v in x[:K]], "grade_min": float(g.min()), "grade_max": float(g.max())}


def predict_time(model, distance_m, dz_m):
    """Flat time from the power law, plus grade correction beta * dz / 1000."""
    flat = model["riegel"]["a"] * distance_m ** model["riegel"]["b"]
    return flat + model["grade"]["beta"] * dz_m / 1000.0, flat


def hms(t):
    t = int(round(t))
    h, r = divmod(t, 3600)
    m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
