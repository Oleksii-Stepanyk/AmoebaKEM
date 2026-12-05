"""Stage-9 (fix) tests: with cmp_mode='full' the bug and the attack are gone,
and honest behaviour is byte-for-byte unchanged."""

import numpy as np
import pytest

from attack import pc_attack
from attack.oracle import DecapsOracle, blind_v_coeffs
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


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_blind_modifications_never_accepted_under_full(p):
    """Accept rate of blind-byte-modified (no-flip) ciphertexts == 0 under full."""
    pf = p.with_cmp(CMP_FULL)
    rng = np.random.default_rng(90)
    # the coordinates an attacker WOULD target are the every4-blind ones
    targets = blind_v_coeffs(p)
    for _ in range(5):  # several keys; run_stats does the full 100
        pk, sk = pke.keygen(pf, rng)
        m = rng.integers(0, 2, size=pf.k, dtype=np.uint8)
        ct, _ = kem.encaps_with_m(pk, m, pf)
        for j in targets:
            for delta in (2, 4, 6, 8):
                cand = _modify_v_coeff(ct, j, delta, pf)
                u, v = deser_ct(cand, pf)
                mprime, status = pke.dec(sk, u, v, pf)
                if status != STATUS_FAIL and np.array_equal(mprime, m):
                    # genuine no-flip blind change: MUST be rejected under full
                    assert kem.decaps(sk, cand, pf) != kem.expected_accept_key(m, cand)
                    break


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_attack_fails_cleanly_under_full(p):
    """Under full there are no blind coordinates, so the attack refuses cleanly
    (raises ValueError) rather than crashing or returning a wrong key."""
    pf = p.with_cmp(CMP_FULL)
    rng = np.random.default_rng(91)
    pk, sk = pke.keygen(pf, rng)
    oracle = DecapsOracle(sk, pf)
    assert blind_v_coeffs(pf) == []
    with pytest.raises(ValueError):
        pc_attack.recover_secret(pk, oracle, pf, variant="naive", rng=rng)
    # no queries were spent on an impossible attack
    assert oracle.query_count == 0


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_honest_K_identical_buggy_and_fixed(p):
    """The fix changes nothing for honest ciphertexts: same K from every4 & full."""
    rng = np.random.default_rng(92)
    pk, sk = pke.keygen(p, rng)
    pf = p.with_cmp(CMP_FULL)
    for _ in range(50):
        m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
        ct, K = kem.encaps_with_m(pk, m, p)
        assert kem.decaps(sk, ct, p) == K        # buggy mode accepts
        assert kem.decaps(sk, ct, pf) == K        # fixed mode accepts, same K


@pytest.mark.slow
@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_correctness_preserved_under_full_bulk(p):
    """>= 1000 honest Encaps/Decaps agree under the fixed comparison."""
    pf = p.with_cmp(CMP_FULL)
    rng = np.random.default_rng(93)
    pk, sk = pke.keygen(pf, rng)
    for _ in range(1000):
        ct, K = kem.encaps(pk, pf, rng)
        assert kem.decaps(sk, ct, pf) == K
