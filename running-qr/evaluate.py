"""Test the trained model on data it has not seen, plus numerical checks.
Usage: python evaluate.py   (run train.py first)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))
from linalg_qr import householder_qr, lstsq_qr, classical_gs, modified_gs  # noqa: E402
from running import load_best_efforts, load_runs, fit_riegel, grade_design, predict_time, hms  # noqa: E402

ROOT = Path(__file__).parent
model = json.loads((ROOT / "model.json").read_text())

print("1) Out-of-sample run: ITB Ganesha -> ITB Jatinangor, 18 Dec 2026")
test = json.loads((ROOT / "data/test_run_2026-12-18.json").read_text())
run, summ = test["runs"][0], test["summary"]
dist = summ["distance_m"]
dz = run["altitude"][-1] - run["altitude"][0]
pred, flat = predict_time(model, dist, dz)
actual = summ["moving_time_s"]
print(f"   distance {dist/1000:.2f} km, net dz {dz:+.1f} m")
print(f"   predicted flat {hms(flat)}, with grade {hms(pred)}")
print(f"   actual moving  {hms(actual)}  -> error {100*(pred/actual-1):+.1f}%")
classic = 4585 * (dist / 10000) ** 1.06 + (pred - flat)
print(f"   classic Riegel b=1.06 from 10K PR, + grade: {hms(classic)} -> error {100*(classic/actual-1):+.1f}%")

print("\n2) Leave-one-out on best efforts")
D, T, labels = load_best_efforts(ROOT / "data/best_efforts.csv")
for i in range(len(D)):
    m = np.arange(len(D)) != i
    r = fit_riegel(D[m], T[m])
    p = r["a"] * D[i] ** r["b"]
    print(f"   {labels[i]:>8}: actual {hms(T[i]):>6}  predicted {hms(p):>6}  error {100*(p/T[i]-1):+5.1f}%  (b={r['b']:.3f})")

print("\n3) Householder QR vs numpy.linalg.lstsq")
runs = load_runs(ROOT / "data/train_streams.json")
A, p, g, rid = grade_design(runs)
x, _, _ = lstsq_qr(A, p)
xn = np.linalg.lstsq(A, p, rcond=None)[0]
print(f"   grade model: max |difference| = {np.abs(x - xn).max():.1e}")
print(f"   cond(A) = {np.linalg.cond(A):.1f}, cond(A^T A) = {np.linalg.cond(A.T @ A):.1f}")

print("\n4) Loss of orthogonality ||Q^T Q - I||")
V = np.column_stack([np.log(D) ** k for k in range(5)])
for name, M in [("grade, linear", A), ("polynomial in ln D", V)]:
    n = M.shape[1]
    Qh = householder_qr(M)[0][:, :n]
    o = lambda Q: np.linalg.norm(Q.T @ Q - np.eye(n), 2)
    print(f"   {name:<20} cond {np.linalg.cond(M):.1e}  CGS {o(classical_gs(M)):.1e}"
          f"  MGS {o(modified_gs(M)):.1e}  Householder {o(Qh):.1e}")
