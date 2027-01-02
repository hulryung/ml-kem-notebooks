"""LLL (Lenstra–Lenstra–Lovász) basis reduction.

Takes a basis (rows are vectors) and returns a reduced basis whose first
vector is short. Pure-Python educational implementation: after each change to
the basis it recomputes only the Gram-Schmidt rows it is about to use. Fine up
to n ~ 40.
"""
from __future__ import annotations
import numpy as np


def _gso_row(B: np.ndarray, B_star: np.ndarray, mu: np.ndarray, i: int) -> None:
    """Recompute row i of B_star and mu in place, given correct rows 0..i-1."""
    b = B[i].astype(np.float64)
    B_star[i] = b
    for j in range(i):
        denom = np.dot(B_star[j], B_star[j])
        mu[i, j] = 0.0 if denom == 0 else np.dot(b, B_star[j]) / denom
        B_star[i] = B_star[i] - mu[i, j] * B_star[j]


def gram_schmidt(B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gram-Schmidt orthogonalization.

    Args:
        B: (n, m) array of lattice basis vectors (rows).
    Returns:
        (B_star, mu) where B_star[i] is the i-th GSO vector,
        mu[i, j] is the projection coefficient of b_i onto b*_j for j < i.
    """
    B = B.astype(np.float64)
    n = B.shape[0]
    B_star = np.zeros_like(B)
    mu = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        _gso_row(B, B_star, mu, i)
    return B_star, mu


def lll_reduce(B: np.ndarray, delta: float = 0.75) -> np.ndarray:
    """LLL-reduce the basis B (rows are vectors) with parameter delta.

    Standard delta range: 1/4 < delta < 1. Common choice: 3/4 for speed,
    0.99 for stronger reduction. Returns a new int64 array.
    """
    if not (0.25 < delta < 1.0):
        raise ValueError(f"delta must be in (1/4, 1), got {delta}")
    B = B.astype(np.int64).copy()
    n = B.shape[0]

    # Row i of the GSO depends only on b_0..b_i, and each step below looks only at
    # rows k-1 and k, so later rows can stay stale until k reaches them.
    B_star, mu = gram_schmidt(B)
    k = 1
    while k < n:
        # Size reduction: make |mu[k, j]| <= 1/2 for j < k.
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                r = int(round(mu[k, j]))
                B[k] = B[k] - r * B[j]
                _gso_row(B, B_star, mu, k)

        # Lovász condition: ||b*_k||^2 >= (delta - mu[k, k-1]^2) * ||b*_{k-1}||^2
        lhs = np.dot(B_star[k], B_star[k])
        rhs = (delta - mu[k, k - 1] ** 2) * np.dot(B_star[k - 1], B_star[k - 1])
        if lhs >= rhs:
            k += 1
            if k < n:
                _gso_row(B, B_star, mu, k)
        else:
            B[[k, k - 1]] = B[[k - 1, k]]
            _gso_row(B, B_star, mu, k - 1)
            _gso_row(B, B_star, mu, k)
            k = max(k - 1, 1)
    return B
