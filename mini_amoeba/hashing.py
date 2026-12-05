"""Hashing / symmetric primitives, with explicit domain separation.

The real Amoeba uses SM3 for all of these.  We substitute the SHA-3 family from
the Python standard library (`hashlib`):

    * SHA3-256  -> fixed 32-byte digests  (H, the hash of the public key)
    * SHAKE256  -> extendable output      (A-expansion, coin expansion G, KDF)

This substitution is documented in README.md.  It is cryptographically sound
and does not affect the structure of the FO transform or the kem-02-1 bug,
which is what we are studying.

DOMAIN SEPARATION
-----------------
Every call prepends a distinct one-byte tag so that, e.g., the hash of a public
key can never collide with coin material or a derived key even on identical
input bytes.  The KDF additionally takes an "acc"/"rej" label, exactly as the
scheme's accept / implicit-reject branches require.
"""

from __future__ import annotations

import hashlib

# One-byte domain-separation tags.  Distinct, fixed, and never reused.
_DS_H = b"\x01"      # H(pk): hash of the public key
_DS_A = b"\x02"      # expand the public ring element `a` from a seed
_DS_G = b"\x03"      # G: expand encryption coins from (m || H(pk))
_DS_KDF = b"\x04"    # KDF: derive the shared secret

# KDF branch labels (kept as bytes so callers cannot accidentally pass a str).
KDF_ACC = b"acc"     # accepting branch: K = KDF("acc" || m || H(ct))
KDF_REJ = b"rej"     # implicit-reject branch: K = KDF("rej" || z || ct)

KEY_BYTES = 32       # shared-secret length
H_BYTES = 32         # H(pk) / H(ct) length


def H(data: bytes) -> bytes:
    """Collision-resistant 32-byte hash (used for H(pk) and H(ct))."""
    return hashlib.sha3_256(_DS_H + data).digest()


def expand_a_bytes(seed: bytes, n_bytes: int) -> bytes:
    """Deterministically expand `seed` into `n_bytes` of XOF output for `a`.

    The caller (ring/pke) turns these bytes into n coefficients in [0, q) by
    rejection sampling.  Kept here so all symmetric output goes through one
    place with one domain tag.
    """
    return hashlib.shake_256(_DS_A + seed).digest(n_bytes)


def G(data: bytes, out_len: int) -> bytes:
    """Coin-expansion XOF: coins = G(m || H(pk)).

    Returns `out_len` bytes of deterministic pseudorandomness, from which Enc
    draws r, e1, e2 via CBD.  Determinism in (m, H(pk)) is exactly what makes
    the FO re-encryption reproducible.
    """
    return hashlib.shake_256(_DS_G + data).digest(out_len)


def KDF(label: bytes, *parts: bytes) -> bytes:
    """Derive a 32-byte shared secret.

    `label` must be KDF_ACC or KDF_REJ; `parts` are concatenated after it.
        accept:  KDF(KDF_ACC, m, H(ct))
        reject:  KDF(KDF_REJ, z, ct)
    """
    if label not in (KDF_ACC, KDF_REJ):
        raise ValueError(f"KDF label must be acc/rej, got {label!r}")
    h = hashlib.shake_256(_DS_KDF + label)
    for p in parts:
        h.update(p)
    return h.digest(KEY_BYTES)
