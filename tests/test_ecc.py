"""Stage-3 tests for the shortened extended Hamming SECDED code.

The two headline properties are tested EXHAUSTIVELY:
    * every single-bit error is corrected to the right codeword,
    * every double-bit error is detected (status "fail").
"""

import itertools

import numpy as np
import pytest

from mini_amoeba.ecc import STATUS_CORRECTED, STATUS_FAIL, STATUS_OK, HammingSECDED
from mini_amoeba.params import MINI64, MINI96, MINI128

PRESETS = [MINI64, MINI96, MINI128]


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_roundtrip(p):
    code = HammingSECDED(p)
    rng = np.random.default_rng(20)
    for _ in range(200):
        m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
        c = code.encode(m)
        assert c.shape == (p.n,)
        msg, status = code.decode(c)
        assert status == STATUS_OK
        assert np.array_equal(msg, m)


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_all_single_errors_corrected(p):
    """Exhaustive: for a fixed codeword, flipping ANY one of the n bits must be
    corrected back to the original message."""
    code = HammingSECDED(p)
    rng = np.random.default_rng(21)
    m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
    c = code.encode(m)
    for i in range(p.n):
        y = c.copy()
        y[i] ^= 1
        msg, status = code.decode(y)
        assert status == STATUS_CORRECTED, f"bit {i} not flagged corrected"
        assert np.array_equal(msg, m), f"bit {i} corrected to wrong message"


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_all_double_errors_detected(p):
    """Exhaustive over all C(n,2) two-bit error patterns: every one must be
    reported as a failure (never silently mis-corrected)."""
    code = HammingSECDED(p)
    rng = np.random.default_rng(22)
    m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
    c = code.encode(m)
    for i, j in itertools.combinations(range(p.n), 2):
        y = c.copy()
        y[i] ^= 1
        y[j] ^= 1
        _, status = code.decode(y)
        assert status == STATUS_FAIL, f"double error ({i},{j}) not detected"


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_single_errors_from_many_messages(p):
    """Spot-check single-error correction across several random messages (not
    just one), to be sure correctness does not depend on the codeword."""
    code = HammingSECDED(p)
    rng = np.random.default_rng(23)
    for _ in range(20):
        m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
        c = code.encode(m)
        for i in rng.choice(p.n, size=min(8, p.n), replace=False):
            y = c.copy()
            y[i] ^= 1
            msg, status = code.decode(y)
            assert status == STATUS_CORRECTED
            assert np.array_equal(msg, m)


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_dimensions(p):
    code = HammingSECDED(p)
    assert len(code.info_positions) == p.k
    assert len(code.parity_positions) == p.r + 1
    # info and parity partition all n coordinates with no overlap
    allpos = np.concatenate([code.info_positions, code.parity_positions])
    assert sorted(allpos.tolist()) == list(range(p.n))
