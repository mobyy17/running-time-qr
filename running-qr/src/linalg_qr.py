"""Householder QR and least squares, written from scratch (NumPy only for arrays)."""
import numpy as np


def householder_qr(A):
    """Return Q (m x m) and R (m x n) with A = Q R, using Householder reflections."""
    A = np.array(A, dtype=float)
    m, n = A.shape
    Q = np.eye(m)
    for k in range(n):
        x = A[k:, k]
        normx = np.sqrt(x @ x)
        if normx == 0:
            continue
        alpha = -normx if x[0] >= 0 else normx      # alpha = -sign(x1) ||x||
        v = x.copy()
        v[0] -= alpha                               # v = x - alpha e1
        v /= np.sqrt(v @ v)
        A[k:, :] -= 2.0 * np.outer(v, v @ A[k:, :])   # H A
        Q[:, k:] -= 2.0 * np.outer(Q[:, k:] @ v, v)   # Q H
    return Q, A


def back_substitute(R, c):
    n = R.shape[1]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (c[i] - R[i, i + 1:n] @ x[i + 1:n]) / R[i, i]
    return x


def lstsq_qr(A, y):
    """Least squares solution of A x = y. Returns x, standard errors, residual norm."""
    A = np.asarray(A, float)
    y = np.asarray(y, float)
    m, n = A.shape
    Q, R = householder_qr(A)
    c = Q.T @ y
    R1, c1, c2 = R[:n, :n], c[:n], c[n:]
    x = back_substitute(R1, c1)
    s2 = (c2 @ c2) / (m - n) if m > n else float("nan")
    R1inv = np.linalg.inv(R1)
    se = np.sqrt(s2 * np.sum(R1inv ** 2, axis=1))   # diag of s^2 (R1^T R1)^-1
    return x, se, float(np.sqrt(c2 @ c2))


def classical_gs(A):
    A = np.asarray(A, float)
    m, n = A.shape
    Q = np.zeros((m, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            v -= (Q[:, i] @ A[:, j]) * Q[:, i]
        Q[:, j] = v / np.linalg.norm(v)
    return Q


def modified_gs(A):
    V = np.asarray(A, float).copy()
    m, n = V.shape
    Q = np.zeros((m, n))
    for j in range(n):
        Q[:, j] = V[:, j] / np.linalg.norm(V[:, j])
        for k in range(j + 1, n):
            V[:, k] -= (Q[:, j] @ V[:, k]) * Q[:, j]
    return Q
