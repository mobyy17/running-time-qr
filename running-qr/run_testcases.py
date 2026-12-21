"""Test cases for the video demo. Usage: python run_testcases.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))
from linalg_qr import householder_qr, lstsq_qr  # noqa: E402
from running import predict_time, hms  # noqa: E402

ROOT = Path(__file__).parent
ok_all = True


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


print("== Linear algebra ==")
rng = np.random.default_rng(0)
A = rng.normal(size=(8, 3))
Q, R = householder_qr(A)
check("QR reconstructs A (Q R = A)", np.allclose(Q @ R, A), f"max err {np.abs(Q @ R - A).max():.1e}")
check("Q is orthogonal (Q^T Q = I)", np.allclose(Q.T @ Q, np.eye(8)))
check("R is upper triangular", np.allclose(np.tril(R, -1), 0))
y = rng.normal(size=8)
x, _, _ = lstsq_qr(A, y)
check("least squares matches numpy.linalg.lstsq", np.allclose(x, np.linalg.lstsq(A, y, rcond=None)[0]))
xv = np.array([3.0, 4.0])
Qx, Rx = householder_qr(xv.reshape(2, 1))
check("Householder sends (3,4) to (-5,0)", np.allclose(Rx[:, 0], [-5, 0]), f"-> {np.round(Rx[:, 0], 6)}")
D = np.array([400, 805, 1000, 1609, 3219, 5000, 10000.])
_, R7 = householder_qr(np.column_stack([np.ones(7), np.log(D)]))
check("worked example: R1 from Section III-D",
      np.allclose(R7[:2], [[-2.6458, -19.9481], [0, 2.7525]], atol=1e-4))
A3 = np.array([[1., 1.], [1., 2.], [1., 3.]])
x3, _, _ = lstsq_qr(A3, np.array([1., 2., 2.]))
check("small line fit y = 2/3 + 1/2 x", np.allclose(x3, [2 / 3, 0.5]), f"-> {np.round(x3, 4)}")

print("\n== Route predictions ==")
model = json.loads((ROOT / "model.json").read_text())
cases = json.loads((ROOT / "testcases.json").read_text())["predict"]
for c in cases:
    t, _ = predict_time(model, c["km"] * 1000, c["dz"])
    extra = ""
    if "actual_moving_s" in c:
        extra = f", actual {hms(c['actual_moving_s'])} ({100*(t/c['actual_moving_s']-1):+.1f}%)"
    check(c["name"], abs(t - c["expected_s"]) <= 2, f"-> {hms(t)} (expected {hms(c['expected_s'])}{extra})")

print("\nALL PASSED" if ok_all else "\nSOME TESTS FAILED")
sys.exit(0 if ok_all else 1)
