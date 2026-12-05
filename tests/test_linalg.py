"""Stage-7 tests for the mod-q linear solver (tested independently of the attack)."""

import numpy as np
import pytest

from attack.linalg_modq import (
    LinAlgModQError,
    modinv,
    rank_modq,
    solve_modq,
)

Q = 3329


def test_modinv():
    for a in [1, 2, 3, 1664, 3328]:
        assert (a * modinv(a, Q)) % Q == 1
    with pytest.raises(ZeroDivisionError):
        modinv(0, Q)


def _random_full_rank(n, rng):
    while True:
        A = rng.integers(0, Q, size=(n, n), dtype=np.int64)
        if rank_modq(A, Q) == n:
            return A


@pytest.mark.parametrize("n", [1, 2, 8, 32, 64])
def test_square_full_rank_solves(n):
    rng = np.random.default_rng(100 + n)
    for _ in range(5):
        A = _random_full_rank(n, rng)
        x = rng.integers(0, Q, size=n, dtype=np.int64)
        b = (A @ x) % Q
        got = solve_modq(A, b, Q)
        assert np.array_equal(got, x % Q)


@pytest.mark.parametrize("n", [8, 32])
def test_overdetermined_full_column_rank(n):
    rng = np.random.default_rng(200 + n)
    A = _random_full_rank(n, rng)
    extra = rng.integers(0, Q, size=(n // 2, n), dtype=np.int64)
    Abig = np.concatenate([A, extra], axis=0)  # (1.5n) x n, full column rank
    x = rng.integers(0, Q, size=n, dtype=np.int64)
    b = (Abig @ x) % Q
    assert np.array_equal(solve_modq(Abig, b, Q), x % Q)


def test_rank_deficient_detected():
    rng = np.random.default_rng(300)
    A = rng.integers(0, Q, size=(5, 5), dtype=np.int64)
    A[4] = (A[0] + A[1]) % Q  # make row 4 dependent -> rank < 5
    assert rank_modq(A, Q) < 5
    b = rng.integers(0, Q, size=5, dtype=np.int64)
    with pytest.raises(LinAlgModQError):
        solve_modq(A, b, Q)


def test_inconsistent_detected():
    # Two rows with the same A part but different b values -> contradiction.
    A = np.array([[1, 2], [1, 2], [0, 1]], dtype=np.int64)
    b = np.array([3, 4, 1], dtype=np.int64)  # rows 0,1 contradict
    with pytest.raises(LinAlgModQError):
        solve_modq(A, b, Q)
