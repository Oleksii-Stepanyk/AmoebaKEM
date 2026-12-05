"""Stage-2 tests for ring arithmetic in R_q = Z_q[X]/(X^n - X^(n/2) + 1)."""

import numpy as np
import pytest

from mini_amoeba import ring
from mini_amoeba.params import MINI64, MINI96, MINI128

PRESETS = [MINI64, MINI96, MINI128]


def _rand_poly(p, rng):
    return rng.integers(0, p.q, size=p.n, dtype=np.int64)


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_commutativity(p):
    rng = np.random.default_rng(10)
    for _ in range(20):
        a, b = _rand_poly(p, rng), _rand_poly(p, rng)
        assert np.array_equal(ring.mul(a, b, p), ring.mul(b, a, p))


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_associativity(p):
    rng = np.random.default_rng(11)
    for _ in range(20):
        a, b, c = (_rand_poly(p, rng) for _ in range(3))
        left = ring.mul(ring.mul(a, b, p), c, p)
        right = ring.mul(a, ring.mul(b, c, p), p)
        assert np.array_equal(left, right)


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_distributivity(p):
    rng = np.random.default_rng(12)
    for _ in range(20):
        a, b, c = (_rand_poly(p, rng) for _ in range(3))
        left = ring.mul(a, ring.add(b, c, p), p)
        right = ring.add(ring.mul(a, b, p), ring.mul(a, c, p), p)
        assert np.array_equal(left, right)


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_two_multiplications_agree(p):
    rng = np.random.default_rng(13)
    for _ in range(30):
        a, b = _rand_poly(p, rng), _rand_poly(p, rng)
        assert np.array_equal(
            ring.mul_schoolbook(a, b, p), ring.mul_convolve(a, b, p)
        )


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_ring_invariants(p):
    # X^(3n/2) == -1 and X^(3n) == 1  (ζ = X^(n/2) is a primitive 6th root).
    minus_one = np.zeros(p.n, dtype=np.int64)
    minus_one[0] = p.q - 1
    one = np.zeros(p.n, dtype=np.int64)
    one[0] = 1

    e = np.zeros(3 * p.half_n + 1, dtype=np.int64)
    e[3 * p.half_n] = 1  # X^(3n/2)
    assert np.array_equal(ring.poly_reduce(e, p), minus_one)

    e = np.zeros(3 * p.n + 1, dtype=np.int64)
    e[3 * p.n] = 1  # X^(3n)
    assert np.array_equal(ring.poly_reduce(e, p), one)


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_mul_matrix_matches_product(p):
    rng = np.random.default_rng(14)
    for _ in range(10):
        u, s = _rand_poly(p, rng), _rand_poly(p, rng)
        M = ring.mul_matrix(u, p)
        lhs = (M @ s) % p.q
        rhs = ring.mul(u, s, p)
        assert np.array_equal(lhs, rhs)


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_center_roundtrip(p):
    rng = np.random.default_rng(15)
    c = _rand_poly(p, rng)
    centered = ring.center(c, p)
    assert np.array_equal(centered % p.q, c)
    assert centered.min() > -p.q // 2 - 1 and centered.max() <= p.q // 2
