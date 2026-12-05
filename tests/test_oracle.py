"""Stage-6 tests for the oracle and the blind-set computation."""

import numpy as np
import pytest

from attack.oracle import (
    DecapsOracle,
    blind_u_coeffs,
    blind_v_coeffs,
    checked_byte_indices,
)
from mini_amoeba import kem, pke
from mini_amoeba.ecc import STATUS_FAIL
from mini_amoeba.params import CMP_FULL, MINI64, MINI96, MINI128
from mini_amoeba.serialize import deser_ct, ser_ct

PRESETS = [MINI64, MINI96, MINI128]


def _modify_v_coeff(ct, j, delta, p):
    u, v = deser_ct(ct, p)
    v = v.copy()
    v[j] = (v[j] + delta) % p.q
    return ser_ct(u, v, p)


def test_oracle_counts_queries():
    rng = np.random.default_rng(50)
    p = MINI64
    pk, sk = pke.keygen(p, rng)
    oracle = DecapsOracle(sk, p)
    assert oracle.query_count == 0
    ct, K = kem.encaps_with_m(pk, rng.integers(0, 2, p.k, dtype=np.uint8), p)
    assert oracle.query(ct) == K
    assert oracle.query_count == 1
    oracle.query(ct)
    assert oracle.query_count == 2
    oracle.reset_count()
    assert oracle.query_count == 0


def test_oracle_hides_secret_key():
    """The oracle must expose no ordinary `sk` surface (defense-in-depth)."""
    rng = np.random.default_rng(51)
    p = MINI64
    _, sk = pke.keygen(p, rng)
    oracle = DecapsOracle(sk, p)
    assert not hasattr(oracle, "sk")
    # Only the name-mangled private slot holds it; attack code never uses this.
    assert "_DecapsOracle__sk" in vars(oracle)


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_blind_v_coeffs_are_odd_under_every4(p):
    blind = blind_v_coeffs(p)
    assert blind, "every4 must leave some v-coeffs blind"
    assert all(j % 2 == 1 for j in blind), "expected odd v-coefficients to be blind"


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_full_mode_has_no_blind_coeffs(p):
    pf = p.with_cmp(CMP_FULL)
    assert checked_byte_indices(pf) == set(range(pf.ct_bytes))
    assert blind_v_coeffs(pf) == []
    assert blind_u_coeffs(pf) == []


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_computed_blind_set_equals_empirical(p):
    """Compute the blind v-coeffs from the layout, then verify empirically: a
    small no-flip change to coeff j is ACCEPTED iff j is blind (every4)."""
    rng = np.random.default_rng(52)
    pk, sk = pke.keygen(p, rng)
    m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
    ct, _ = kem.encaps_with_m(pk, m, p)

    computed = set(blind_v_coeffs(p))
    empirical = set()
    for j in range(p.n):
        # pick a tiny delta that does not flip bit j (verify with sk, test-only)
        ct_mod = None
        for delta in (2, 4, 6, 8):
            cand = _modify_v_coeff(ct, j, delta, p)
            u, v = deser_ct(cand, p)
            mprime, status = pke.dec(sk, u, v, p)
            if status != STATUS_FAIL and np.array_equal(mprime, m):
                ct_mod = cand
                break
        assert ct_mod is not None, f"could not make a no-flip change at j={j}"
        if kem.decaps(sk, ct_mod, p) == kem.expected_accept_key(m, ct_mod):
            empirical.add(j)

    assert computed == empirical
