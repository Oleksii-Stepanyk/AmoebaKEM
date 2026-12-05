"""(De)serialization of ring elements and ciphertexts.

Layout (no compression; d_v stretch goal not implemented here):
    * each coefficient -> 2 bytes, little-endian uint16
    * ser(poly) = concatenation of the n coefficient encodings, in index order
    * ser(ct)   = ser(u) || ser(v)         (total 4n bytes)

DEFINED BEHAVIOUR FOR OUT-OF-RANGE COEFFICIENTS (attack pin #2)
--------------------------------------------------------------
A canonical ciphertext has every coefficient in [0, q).  Two bytes can hold
values up to 65535, so a malformed/forged stream could encode a coefficient
>= q.  We DEFINE deserialization to REJECT such a stream (raise ValueError)
rather than silently reducing mod q.  Consequences:

  * The attack must therefore always store (v_i + Delta) mod q in canonical
    form before serializing; it never relies on the decoder reducing for it.
  * This is the conservative choice: it means our key-recovery result cannot be
    an artifact of undefined decoder behaviour.

Both directions are covered by tests in tests/test_serialize.py.
"""

from __future__ import annotations

import numpy as np

from .params import Params


def ser_poly(coeffs: np.ndarray, p: Params) -> bytes:
    """Serialize one ring element to 2n bytes (uint16 LE per coefficient).

    Requires every coefficient already in canonical range [0, q).  We refuse to
    serialize anything else so that the only place range is enforced is here and
    in `deser_poly` -- symmetric, auditable behaviour.
    """
    a = np.asarray(coeffs)
    if a.shape != (p.n,):
        raise ValueError(f"expected {p.n} coefficients, got shape {a.shape}")
    # Work in Python ints for the range check to avoid numpy wraparound hiding
    # an out-of-range value.
    a = a.astype(np.int64, copy=False)
    if a.min() < 0 or a.max() >= p.q:
        raise ValueError("coefficient out of canonical range [0, q) during ser")
    return a.astype("<u2").tobytes()


def deser_poly(data: bytes, p: Params) -> np.ndarray:
    """Deserialize 2n bytes back to a length-n int64 coefficient array.

    REJECTS (ValueError) any coefficient >= q -- see the module docstring.
    """
    if len(data) != p.poly_bytes:
        raise ValueError(
            f"expected {p.poly_bytes} bytes for a polynomial, got {len(data)}"
        )
    coeffs = np.frombuffer(data, dtype="<u2").astype(np.int64)
    if coeffs.max(initial=0) >= p.q:
        raise ValueError(
            "coefficient >= q encountered during deser (non-canonical "
            "ciphertext rejected)"
        )
    return coeffs


def ser_ct(u: np.ndarray, v: np.ndarray, p: Params) -> bytes:
    """Serialize a ciphertext: ser(u) || ser(v)."""
    return ser_poly(u, p) + ser_poly(v, p)


def deser_ct(data: bytes, p: Params) -> tuple[np.ndarray, np.ndarray]:
    """Deserialize a ciphertext into (u, v)."""
    if len(data) != p.ct_bytes:
        raise ValueError(f"expected {p.ct_bytes} ciphertext bytes, got {len(data)}")
    half = p.poly_bytes
    u = deser_poly(data[:half], p)
    v = deser_poly(data[half:], p)
    return u, v
