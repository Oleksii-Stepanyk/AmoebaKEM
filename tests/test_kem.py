"""Stage-5 tests for the KEM, the FO transform, and the cmp_mode bug/fix."""

import numpy as np
import pytest

from mini_amoeba import hashing, kem, pke
from mini_amoeba.ecc import STATUS_FAIL
from mini_amoeba.params import CMP_FULL, MINI64, MINI96, MINI128
from mini_amoeba.serialize import deser_ct, ser_ct

PRESETS = [MINI64, MINI96, MINI128]


def _modify_v_coeff(ct: bytes, j: int, delta: int, p) -> bytes:
    """Return ct with coefficient j of v shifted by delta (mod q), re-serialized
    in canonical form (so deserialization never rejects it)."""
    u, v = deser_ct(ct, p)
    v = v.copy()
    v[j] = (v[j] + delta) % p.q
    return ser_ct(u, v, p)


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_encaps_decaps_agree_quick(p):
    rng = np.random.default_rng(40)
    pk, sk = pke.keygen(p, rng)
    for _ in range(100):
        m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
        ct, K = kem.encaps_with_m(pk, m, p)
        assert kem.decaps(sk, ct, p) == K


@pytest.mark.slow
@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_encaps_decaps_agree_bulk(p):
    rng = np.random.default_rng(41)
    pk, sk = pke.keygen(p, rng)
    for _ in range(1000):
        ct, K = kem.encaps(pk, p, rng)
        assert kem.decaps(sk, ct, p) == K


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_implicit_rejection_deterministic_and_differs(p):
    rng = np.random.default_rng(42)
    pk, sk = pke.keygen(p, rng)
    m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
    ct, K = kem.encaps_with_m(pk, m, p)

    # Modify a CHECKED coefficient (even j) -> must reject under every4.
    ct_bad = _modify_v_coeff(ct, j=2, delta=2, p=p)
    K1 = kem.decaps(sk, ct_bad, p)
    K2 = kem.decaps(sk, ct_bad, p)
    assert K1 == K2                      # deterministic
    assert K1 != K                       # reject key differs from the honest key
    assert K1 == hashing.KDF(hashing.KDF_REJ, sk.z, ct_bad)  # it IS the rej branch


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_changing_checked_byte_rejects_both_modes(p):
    rng = np.random.default_rng(43)
    pk, sk = pke.keygen(p, rng)
    m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
    ct, _ = kem.encaps_with_m(pk, m, p)

    # even j -> low byte of v[j] sits at a global index % 4 == 0 (CHECKED).
    j = 2
    low_byte_index = p.poly_bytes + 2 * j  # ser(u) then ser(v); low byte of v[j]
    assert low_byte_index % 4 == 0, "expected an even v-coeff to touch a checked byte"
    ct_mod = _modify_v_coeff(ct, j=j, delta=2, p=p)

    # Confirm the decoded message did NOT change (clean 'reject via cmp', not decode-fail).
    u, v = deser_ct(ct_mod, p)
    mprime, status = pke.dec(sk, u, v, p)
    assert status != STATUS_FAIL and np.array_equal(mprime, m)

    accept_key = kem.expected_accept_key(m, ct_mod)
    assert kem.decaps(sk, ct_mod, p) != accept_key                 # every4 rejects
    assert kem.decaps(sk, ct_mod, p.with_cmp(CMP_FULL)) != accept_key  # full rejects


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_changing_blind_byte_accept_every4_reject_full(p):
    """The crux of kem-02-1: a BLIND-byte change that does not flip any message
    bit is ACCEPTED under the buggy every4 comparison but REJECTED under full."""
    rng = np.random.default_rng(44)
    pk, sk = pke.keygen(p, rng)
    m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
    ct, _ = kem.encaps_with_m(pk, m, p)

    # odd j -> both bytes of v[j] are at global indices % 4 in {2,3} (BLIND).
    j = 3
    lo = p.poly_bytes + 2 * j
    assert lo % 4 != 0 and (lo + 1) % 4 != 0, "expected an odd v-coeff to be blind"

    ct_mod = _modify_v_coeff(ct, j=j, delta=2, p=p)

    # Verify the small shift did not flip the decoded bit (uses sk; test-only).
    u, v = deser_ct(ct_mod, p)
    mprime, status = pke.dec(sk, u, v, p)
    assert status != STATUS_FAIL and np.array_equal(mprime, m), "setup: bit flipped"

    accept_key = kem.expected_accept_key(m, ct_mod)
    assert kem.decaps(sk, ct_mod, p) == accept_key                     # every4 ACCEPTS
    assert kem.decaps(sk, ct_mod, p.with_cmp(CMP_FULL)) != accept_key   # full REJECTS


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_malformed_ciphertext_is_implicit_reject(p):
    rng = np.random.default_rng(45)
    pk, sk = pke.keygen(p, rng)
    m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
    ct, _ = kem.encaps_with_m(pk, m, p)
    # Force a coefficient to q (non-canonical) at the byte level.
    bad = bytearray(ct)
    bad[0:2] = (p.q).to_bytes(2, "little")
    K = kem.decaps(sk, bytes(bad), p)
    assert K == hashing.KDF(hashing.KDF_REJ, sk.z, bytes(bad))
