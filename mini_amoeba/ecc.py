"""Shortened extended Hamming SECDED code of length exactly n.

PROPERTIES (proven exhaustively by tests, not merely asserted here):
    * corrects ALL single-bit errors (SEC),
    * detects ALL double-bit errors (DED).

CONSTRUCTION (parity-check matrix H, size (r+1) x n over GF(2))
--------------------------------------------------------------
Each of the n coordinates gets an (r+1)-bit column:

    * coordinate 0 is the "overall parity" coordinate: its top r bits are 0 and
      its bottom bit is 1;
    * coordinate i (1 <= i <= n-1) has top r bits = binary(i) (bit b in row b)
      and bottom bit 1.

So the bottom row of H is all-ones (the extended / overall parity check), and
the top r rows hold a distinct nonzero "address" for every non-zero coordinate.
Because i ranges over 1..n-1 <= 2^r - 1, all addresses are distinct and fit in
r bits -- this is exactly why the brief needs 2^r >= n.

SYNDROME DECODING
-----------------
s = H y^T  (length r+1).  Let `ov = s[r]` (overall-parity bit) and
`top = s[0:r]` (the address part).

    s == 0                      -> no error            (status "ok")
    ov == 1                     -> odd # of errors; assume 1, at the coordinate
                                   whose address == top (top==0 => coordinate 0),
                                   flip it                (status "corrected")
    ov == 0 and s != 0          -> even # of errors (>=2) with nonzero address
                                   => a double error      (status "fail")

A genuine single error gives ov=1 and top=address_i, so it is always locatable.
A genuine double error (positions i!=j) gives ov=0 and top = addr_i XOR addr_j
!= 0, so it is always *detected* and never miscorrected as a single error.

ENCODING is systematic: the k = n-r-1 message bits occupy the "information"
coordinates; the r+1 "parity" coordinates (coordinate 0 plus the power-of-two
coordinates 1,2,4,...,2^(r-1)) are filled so that H c^T = 0.
"""

from __future__ import annotations

import numpy as np

from .params import Params

# Decode status codes.
STATUS_OK = "ok"              # received word was already a codeword
STATUS_CORRECTED = "corrected"  # exactly one bit flipped and repaired
STATUS_FAIL = "fail"         # double error detected (or uncorrectable)


def _gf2_inverse(M: np.ndarray) -> np.ndarray:
    """Invert a square 0/1 matrix over GF(2) via Gauss-Jordan. Raises if singular."""
    m = M.shape[0]
    A = M.astype(np.uint8).copy() % 2
    I = np.eye(m, dtype=np.uint8)
    for col in range(m):
        # find pivot row at/below `col` with a 1 in this column
        piv = None
        for row in range(col, m):
            if A[row, col]:
                piv = row
                break
        if piv is None:
            raise ValueError("matrix not invertible over GF(2)")
        if piv != col:
            A[[col, piv]] = A[[piv, col]]
            I[[col, piv]] = I[[piv, col]]
        # eliminate this column from every other row
        for row in range(m):
            if row != col and A[row, col]:
                A[row] ^= A[col]
                I[row] ^= I[col]
    return I


class HammingSECDED:
    """Shortened extended Hamming SECDED encoder/decoder for a given Params."""

    def __init__(self, p: Params):
        self.p = p
        self.n = p.n
        self.r = p.r
        self.k = p.k
        rows = self.r + 1

        # Build the parity-check matrix H (rows x n).
        H = np.zeros((rows, self.n), dtype=np.uint8)
        for i in range(self.n):
            if i == 0:
                H[rows - 1, 0] = 1  # overall parity bit only
            else:
                for b in range(self.r):
                    H[b, i] = (i >> b) & 1
                H[rows - 1, i] = 1  # overall parity covers every coordinate
        self.H = H

        # address -> coordinate map, used to locate a single-error position.
        # address of coordinate i (i>=1) is i itself; coordinate 0 has address 0.
        self.addr_to_coord = {0: 0}
        for i in range(1, self.n):
            self.addr_to_coord[i] = i

        # Parity coordinates: coordinate 0 (overall) + powers of two 2^b.
        parity = [0] + [1 << b for b in range(self.r)]
        parity_set = set(parity)
        self.parity_positions = np.array(sorted(parity), dtype=np.int64)
        self.info_positions = np.array(
            [i for i in range(self.n) if i not in parity_set], dtype=np.int64
        )
        assert len(self.info_positions) == self.k
        assert len(self.parity_positions) == rows

        # Systematic encoding map: c_parity = (B^{-1} @ (H_info @ m)) mod 2.
        H_info = H[:, self.info_positions]          # rows x k
        H_par = H[:, self.parity_positions]         # rows x rows (square)
        B_inv = _gf2_inverse(H_par)
        self.enc_map = (B_inv @ H_info) % 2         # rows x k

    # ---- encode -------------------------------------------------------------

    def encode(self, msg_bits: np.ndarray) -> np.ndarray:
        """Encode k message bits (0/1) into an n-bit codeword (0/1)."""
        m = np.asarray(msg_bits, dtype=np.uint8).reshape(-1) % 2
        if m.shape[0] != self.k:
            raise ValueError(f"expected {self.k} message bits, got {m.shape[0]}")
        c = np.zeros(self.n, dtype=np.uint8)
        c[self.info_positions] = m
        c[self.parity_positions] = (self.enc_map @ m) % 2
        return c

    # ---- decode -------------------------------------------------------------

    def decode(self, word_bits: np.ndarray) -> tuple[np.ndarray, str]:
        """Decode an n-bit received word.

        Returns (message_bits, status) with status in {ok, corrected, fail}.
        On "fail" the returned message bits are best-effort and must not be
        trusted (the KEM folds "fail" into implicit rejection).
        """
        y = np.asarray(word_bits, dtype=np.uint8).reshape(-1) % 2
        if y.shape[0] != self.n:
            raise ValueError(f"expected {self.n} bits, got {y.shape[0]}")

        s = (self.H @ y) % 2
        ov = int(s[self.r])
        top = s[: self.r]

        if not s.any():
            status = STATUS_OK
        elif ov == 1:
            addr = int(sum(int(top[b]) << b for b in range(self.r)))
            pos = self.addr_to_coord.get(addr)
            if pos is None:
                # address not in use: cannot be a single error -> uncorrectable
                return self._extract(y), STATUS_FAIL
            y = y.copy()
            y[pos] ^= 1
            status = STATUS_CORRECTED
        else:
            # ov == 0 and syndrome nonzero -> double error detected
            return self._extract(y), STATUS_FAIL

        return self._extract(y), status

    def _extract(self, codeword: np.ndarray) -> np.ndarray:
        """Read the k message bits out of a (corrected) codeword."""
        return codeword[self.info_positions].copy()
