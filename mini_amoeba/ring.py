"""Polynomial arithmetic in R_q = Z_q[X] / (X^n - X^(n/2) + 1).

The modulus f = X^n - X^(n/2) + 1 is the toy analogue of Amoeba's cyclotomic
trinomial.  It equals Phi_6(X^(n/2)) where Phi_6(Y) = Y^2 - Y + 1, so if ζ
denotes X^(n/2) in the ring then ζ satisfies ζ^2 = ζ - 1, i.e. ζ is a primitive
6th root of unity.  Two consequences we test explicitly:

    X^(3n/2) = ζ^3 = -1,      X^(3n) = ζ^6 = 1.

REDUCTION RULE
--------------
From f = 0:  X^n = X^(n/2) - 1.  Hence for any degree d >= n,
    X^d = X^(d-n) * X^n = X^(d-n+n/2) - X^(d-n).
We apply this to the top coefficient and sweep degrees from high to low in a
single pass: each rewrite sends degree d to the strictly smaller degrees
d-n/2 and d-n, both of which are still visited later in the same descending
sweep, so one pass fully reduces any polynomial.

All arithmetic is done in int64 and reduced into the canonical range [0, q).
Two independent multiplications are provided (schoolbook O(n^2) loop and
numpy-convolution) and a test asserts they always agree.
"""

from __future__ import annotations

import numpy as np

from .params import Params


def _as_int_array(a) -> np.ndarray:
    return np.asarray(a, dtype=np.int64)


def poly_reduce(coeffs, p: Params) -> np.ndarray:
    """Reduce a polynomial of ANY length modulo f, then modulo q.

    Input: 1-D integer array, index = degree (may be shorter or longer than n).
    Output: length-n int64 array with every coefficient in [0, q).
    """
    c = _as_int_array(coeffs).copy()
    n, half, q = p.n, p.half_n, p.q

    if c.shape[0] < n:
        # Pad up to length n so the result array is well defined.
        c = np.concatenate([c, np.zeros(n - c.shape[0], dtype=np.int64)])

    # Sweep from the highest degree down to n, folding each high term back in.
    for d in range(c.shape[0] - 1, n - 1, -1):
        top = c[d]
        if top == 0:
            continue
        c[d - half] += top   # + X^(d - n/2)
        c[d - n] -= top      # - X^(d - n)
        c[d] = 0

    return (c[:n] % q + q) % q


def add(a, b, p: Params) -> np.ndarray:
    """(a + b) mod q, coefficientwise."""
    return (_as_int_array(a) + _as_int_array(b)) % p.q


def sub(a, b, p: Params) -> np.ndarray:
    """(a - b) mod q, coefficientwise, result in [0, q)."""
    return (_as_int_array(a) - _as_int_array(b)) % p.q


def mul_schoolbook(a, b, p: Params) -> np.ndarray:
    """Multiply via an explicit O(n^2) convolution, then reduce.

    Deliberately the slow, obviously-correct reference implementation.
    """
    a = _as_int_array(a)
    b = _as_int_array(b)
    n = p.n
    full = np.zeros(2 * n - 1, dtype=np.int64)
    for i in range(n):
        ai = int(a[i])
        if ai == 0:
            continue
        for j in range(n):
            full[i + j] += ai * int(b[j])
    return poly_reduce(full, p)


def mul_convolve(a, b, p: Params) -> np.ndarray:
    """Multiply via numpy.convolve (the fast path), then reduce.

    Independent of mul_schoolbook; a test asserts the two always agree.
    """
    a = _as_int_array(a)
    b = _as_int_array(b)
    # Reduce factors mod q first to keep the convolution products bounded.
    full = np.convolve(a % p.q, b % p.q)
    return poly_reduce(full, p)


# The project's default multiply is the fast one.
def mul(a, b, p: Params) -> np.ndarray:
    return mul_convolve(a, b, p)


def mul_matrix(u, p: Params) -> np.ndarray:
    """Build the n x n matrix M(u) over Z_q with  M(u) @ s == u * s  in R_q.

    Column j is the reduction of X^j * u (i.e. u shifted up by j degrees).  Then
        (M @ s)[i] = sum_j M[i,j] s_j = coeff_i( u * sum_j s_j X^j ) = (u*s)_i.
    This matrix is what turns each recovered coordinate x_i into one linear
    equation in the secret s during the attack.
    """
    u = _as_int_array(u)
    n = p.n
    M = np.zeros((n, n), dtype=np.int64)
    for j in range(n):
        shifted = np.zeros(n + j, dtype=np.int64)
        shifted[j:] = u  # X^j * u  (degrees j .. n-1+j)
        M[:, j] = poly_reduce(shifted, p)
    return M


def center(coeffs, p: Params) -> np.ndarray:
    """Map coefficients from [0, q) to the balanced range (-q/2, q/2].

    Used to read a recovered secret back as small signed values.
    """
    c = _as_int_array(coeffs) % p.q
    return np.where(c > p.q // 2, c - p.q, c)
