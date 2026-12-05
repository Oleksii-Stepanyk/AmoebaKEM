"""Stage-1 tests for (de)serialization, including the DEFINED rejection of
non-canonical (coefficient >= q) streams (attack pin #2)."""

import numpy as np
import pytest

from mini_amoeba import serialize as ser
from mini_amoeba.params import MINI64, MINI96, MINI128

PRESETS = [MINI64, MINI96, MINI128]


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_poly_roundtrip(p):
    rng = np.random.default_rng(1)
    coeffs = rng.integers(0, p.q, size=p.n, dtype=np.int64)
    out = ser.deser_poly(ser.ser_poly(coeffs, p), p)
    assert np.array_equal(out, coeffs)


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_ct_roundtrip_and_length(p):
    rng = np.random.default_rng(2)
    u = rng.integers(0, p.q, size=p.n, dtype=np.int64)
    v = rng.integers(0, p.q, size=p.n, dtype=np.int64)
    blob = ser.ser_ct(u, v, p)
    assert len(blob) == p.ct_bytes == 4 * p.n
    u2, v2 = ser.deser_ct(blob, p)
    assert np.array_equal(u2, u) and np.array_equal(v2, v)


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_boundary_values(p):
    # 0 and q-1 are the extreme canonical values; both must survive a roundtrip.
    coeffs = np.array([0, p.q - 1] + [1] * (p.n - 2), dtype=np.int64)
    out = ser.deser_poly(ser.ser_poly(coeffs, p), p)
    assert np.array_equal(out, coeffs)


@pytest.mark.parametrize("bad", [3329, 3330, 65535])
def test_deser_rejects_coeff_ge_q(bad):
    # Hand-craft a byte stream whose first coefficient is >= q and check that
    # deserialization REJECTS it rather than silently reducing.
    p = MINI64
    coeffs = np.zeros(p.n, dtype=np.int64)
    raw = coeffs.astype("<u2").tobytes()
    forged = np.frombuffer(raw, dtype="<u2").copy()
    forged[0] = bad
    with pytest.raises(ValueError):
        ser.deser_poly(forged.tobytes(), p)


def test_ser_rejects_out_of_range_input():
    p = MINI64
    coeffs = np.zeros(p.n, dtype=np.int64)
    coeffs[0] = p.q  # exactly q is already out of [0, q)
    with pytest.raises(ValueError):
        ser.ser_poly(coeffs, p)
    coeffs[0] = -1
    with pytest.raises(ValueError):
        ser.ser_poly(coeffs, p)


def test_deser_rejects_wrong_length():
    p = MINI64
    with pytest.raises(ValueError):
        ser.deser_poly(b"\x00" * (p.poly_bytes - 2), p)
    with pytest.raises(ValueError):
        ser.deser_ct(b"\x00" * (p.ct_bytes + 2), p)
