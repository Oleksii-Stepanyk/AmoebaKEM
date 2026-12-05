"""Decapsulation oracle and the (generic) computation of the blind-byte set.

The oracle wraps Decaps around a hidden secret key, counts queries, and returns
only the shared secret K'.  The attacker decides accept/reject by comparing K'
to KDF("acc" || m || H(ct_modified)), which it can compute because it chose m.

The secret key is stored in a name-mangled attribute so that the attack code,
which is handed only (pk, oracle), has no ordinary way to read it.  A test
asserts there is no public `sk` surface.
"""

from __future__ import annotations

import numpy as np

from mini_amoeba import kem
from mini_amoeba.params import CMP_FULL, Params
from mini_amoeba.pke import SecretKey


class DecapsOracle:
    """A decapsulation oracle with a hidden secret key and a query counter."""

    def __init__(self, sk: SecretKey, p: Params):
        # Name-mangled: accessible only as oracle._DecapsOracle__sk, never `.sk`.
        self.__sk = sk
        self._p = p
        self.queries = 0

    def query(self, ct: bytes) -> bytes:
        """Decapsulate `ct`, counting the call.  Returns K' only."""
        self.queries += 1
        return kem.decaps(self.__sk, ct, self._p)

    @property
    def query_count(self) -> int:
        return self.queries

    def reset_count(self) -> None:
        self.queries = 0


# ---- blind-set computation (generic: from cmp_mode + serialization layout) --


def checked_byte_indices(p: Params) -> set[int]:
    """The set of ciphertext byte indices that cmp() actually compares.

    Derived from cmp_mode, NOT hardcoded:
        full   -> every byte is checked
        every4 -> only indices with i % 4 == 0
    """
    if p.cmp_mode == CMP_FULL:
        return set(range(p.ct_bytes))
    return {i for i in range(p.ct_bytes) if i % 4 == 0}


def _coeff_byte_span(poly_offset: int, j: int, p: Params) -> tuple[int, int]:
    """Global byte indices (low, high) of coefficient j within a polynomial that
    starts at `poly_offset` in the ciphertext."""
    lo = poly_offset + p.coeff_bytes * j
    return lo, lo + 1


def blind_v_coeffs(p: Params) -> list[int]:
    """Coefficients j of v whose BOTH serialized bytes are unchecked.

    v is serialized after u, so its polynomial offset is p.poly_bytes.
    """
    checked = checked_byte_indices(p)
    out = []
    for j in range(p.n):
        lo, hi = _coeff_byte_span(p.poly_bytes, j, p)
        if lo not in checked and hi not in checked:
            out.append(j)
    return out


def blind_u_coeffs(p: Params) -> list[int]:
    """Coefficients j of u whose BOTH serialized bytes are unchecked (u offset 0).

    Used only by the stretch-goal variant that reads secret coefficients via u.
    """
    checked = checked_byte_indices(p)
    out = []
    for j in range(p.n):
        lo, hi = _coeff_byte_span(0, j, p)
        if lo not in checked and hi not in checked:
            out.append(j)
    return out
