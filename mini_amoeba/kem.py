"""The KEM wrapper: Encaps / Decaps with the FO transform and the kem-02-1 bug.

Encaps(pk):
    m <- random k bits
    coins = G(m || H(pk));   ct = Enc(pk, m; coins)
    K = KDF("acc" || m || H(ct))

Decaps(sk, ct):
    (m', status) = Dec(sk, ct)
    status == fail            -> implicit rejection (NOT an error code; we isolate
                                 kem-02-1 and deliberately do not reproduce kem-02-6)
    else re-encrypt ct' = Enc(pk, m'; G(m' || H(pk)))
    accept = (status != fail) AND cmp(ct, ct')
    K = KDF("acc" || m' || H(ct))   if accept
        KDF("rej" || z   || ct)     otherwise
    (both are computed, then selected, to mimic a constant-time structure.)

THE BUG lives in cmp():
    cmp_mode == "every4" -> only bytes with index % 4 == 0 are compared.  Three
                            quarters of the ciphertext are never checked, so they
                            can be modified freely without affecting acceptance.
    cmp_mode == "full"   -> all bytes compared with hmac.compare_digest (the FIX).
"""

from __future__ import annotations

import hmac

import numpy as np

from . import hashing, pke
from .ecc import STATUS_FAIL
from .params import CMP_FULL, Params
from .serialize import deser_ct, ser_ct


def pack_bits(bits: np.ndarray) -> bytes:
    """Pack a 0/1 array into bytes (MSB-first within each byte, numpy default).

    Used identically by Encaps and by the Decaps re-encryption, so the exact
    convention does not matter as long as it is consistent."""
    return np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()


def cmp_ct(a: bytes, b: bytes, p: Params) -> bool:
    """Compare two serialized ciphertexts under the configured cmp_mode.

    This is the one function the whole project turns on.
    """
    if p.cmp_mode == CMP_FULL:
        # FIX: constant-time comparison of the entire ciphertext.
        return hmac.compare_digest(a, b)
    # BUG kem-02-1: stride-4 comparison -> only bytes 0,4,8,... are ever checked.
    return hmac.compare_digest(bytes(a[::4]), bytes(b[::4]))


def encaps_with_m(pk: pke.PublicKey, m_bits: np.ndarray, p: Params) -> tuple[bytes, bytes]:
    """Deterministic Encaps for a CHOSEN message m (used by honest callers and by
    the attacker, who must know m to interpret the oracle)."""
    m_bits = np.asarray(m_bits, dtype=np.uint8)
    m_bytes = pack_bits(m_bits)
    h_pk = hashing.H(pke.serialize_pk(pk, p))
    coins = hashing.G(m_bytes + h_pk, pke.coins_len(p))
    u, v = pke.enc(pk, m_bits, coins, p)
    ct = ser_ct(u, v, p)
    K = hashing.KDF(hashing.KDF_ACC, m_bytes, hashing.H(ct))
    return ct, K


def encaps(pk: pke.PublicKey, p: Params, rng: np.random.Generator) -> tuple[bytes, bytes]:
    """Standard Encaps: pick a random message and encapsulate."""
    m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
    return encaps_with_m(pk, m, p)


def expected_accept_key(m_bits: np.ndarray, ct: bytes) -> bytes:
    """K the oracle returns on ACCEPT for message m and (possibly modified) ct.

    The attacker can compute this because it chose m; comparing the oracle's
    output to this value is exactly the plaintext-checking oracle.  No secret
    key is involved.
    """
    return hashing.KDF(hashing.KDF_ACC, pack_bits(m_bits), hashing.H(ct))


def decaps(sk: pke.SecretKey, ct: bytes, p: Params) -> bytes:
    """Decapsulate, returning the shared secret K (accept) or an implicit-reject
    key.  Never raises on a malformed ciphertext: that too becomes an implicit
    rejection."""
    K_rej = hashing.KDF(hashing.KDF_REJ, sk.z, ct)

    try:
        u, v = deser_ct(ct, p)
    except ValueError:
        # Non-canonical ciphertext (e.g. a coefficient >= q): implicit reject.
        return K_rej

    mprime, status = pke.dec(sk, u, v, p)
    m_bytes = pack_bits(mprime)

    # Always compute the accepting key (constant-time structure), even on fail.
    K_acc = hashing.KDF(hashing.KDF_ACC, m_bytes, hashing.H(ct))

    accept = False
    if status != STATUS_FAIL:
        # Re-encrypt deterministically and compare.
        coins = hashing.G(m_bytes + sk.h_pk, pke.coins_len(p))
        u2, v2 = pke.enc(sk.pk, mprime, coins, p)
        ct2 = ser_ct(u2, v2, p)
        accept = cmp_ct(ct, ct2, p)

    return K_acc if accept else K_rej
