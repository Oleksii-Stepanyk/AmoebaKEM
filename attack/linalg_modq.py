"""Linear algebra over the prime field Z_q (q = 3329): our own Gaussian
elimination, used to solve for the secret s from the recovered equations.

Everything is implemented from scratch (no sympy / no modular numpy tricks) so
each step can be explained in the defense.  q must be prime for inverses to
exist via Fermat's little theorem.
"""

from __future__ import annotations

import numpy as np


class LinAlgModQError(Exception):
    """Raised for rank-deficient or inconsistent systems."""


def modinv(a: int, q: int) -> int:
    """Inverse of a mod q, for q prime: a^(q-2) mod q."""
    a %= q
    if a == 0:
        raise ZeroDivisionError("no inverse of 0 mod q")
    return pow(a, q - 2, q)


def _row_reduce(M: np.ndarray, ncols_A: int, q: int) -> tuple[np.ndarray, list[int]]:
    """Reduced row echelon form of augmented matrix M over Z_q.

    Returns (reduced matrix, list of pivot columns restricted to the first
    `ncols_A` columns, i.e. the coefficient part).
    """
    M = (M % q).astype(np.int64).copy()
    m = M.shape[0]
    row = 0
    pivots: list[int] = []
    for col in range(ncols_A):
        # find a pivot at or below `row`
        piv = None
        for rr in range(row, m):
            if M[rr, col] % q != 0:
                piv = rr
                break
        if piv is None:
            continue
        if piv != row:
            M[[row, piv]] = M[[piv, row]]
        inv = modinv(int(M[row, col]), q)
        M[row] = (M[row] * inv) % q
        for rr in range(m):
            if rr != row and M[rr, col] % q != 0:
                M[rr] = (M[rr] - M[rr, col] * M[row]) % q
        pivots.append(col)
        row += 1
        if row == m:
            break
    return M, pivots


def rank_modq(A: np.ndarray, q: int) -> int:
    """Rank of A over Z_q."""
    A = np.asarray(A, dtype=np.int64)
    _, pivots = _row_reduce(A, A.shape[1], q)
    return len(pivots)


def solve_modq(A: np.ndarray, b: np.ndarray, q: int) -> np.ndarray:
    """Solve A x = b over Z_q.

    A may be square or overdetermined (m >= n rows).  Requires full COLUMN rank
    (rank == n) and consistency; otherwise raises LinAlgModQError.
    """
    A = np.asarray(A, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64).reshape(-1)
    m, n = A.shape
    if b.shape[0] != m:
        raise ValueError("A and b have incompatible shapes")

    aug = np.concatenate([A % q, (b % q).reshape(-1, 1)], axis=1)
    R, pivots = _row_reduce(aug, n, q)

    if len(pivots) < n:
        raise LinAlgModQError(f"rank-deficient: rank {len(pivots)} < n {n}")

    # Consistency: a row that is all-zero in the A part but nonzero in b is a
    # contradiction (0 == nonzero).
    for rr in range(m):
        if not R[rr, :n].any() and R[rr, n] % q != 0:
            raise LinAlgModQError("inconsistent system")

    # With full column rank, pivot i sits in column i; read the solution off.
    x = np.zeros(n, dtype=np.int64)
    for i, col in enumerate(pivots):
        x[col] = R[i, n] % q
    return x
