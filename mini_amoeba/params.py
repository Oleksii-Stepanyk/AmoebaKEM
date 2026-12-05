"""Scheme parameters for MiniAmoeba.

A single frozen dataclass `Params` holds everything the other modules need, and
three presets (n = 64, 96, 128) are provided.  Every derived quantity is a
property with a short derivation in its docstring, because each one must be
explainable line-by-line in the oral defense.

Ring:          R_q = Z_q[X] / (X^n - X^(n/2) + 1)
Modulus:       q = 3329 (prime)
Noise:         centered binomial distribution CBD_eta, eta = 2  (coeffs in [-2, 2])
ECC:           shortened extended Hamming SECDED code of length exactly n
Serialization: 2 bytes per coefficient, little-endian uint16; ct = ser(u) || ser(v)
"""

from __future__ import annotations

from dataclasses import dataclass


# cmp_mode values (the whole point of the exercise lives here):
#   "every4" -> BUG kem-02-1: only bytes with index % 4 == 0 are compared.
#   "full"   -> FIX: all bytes compared in constant time.
CMP_EVERY4 = "every4"
CMP_FULL = "full"
_VALID_CMP_MODES = (CMP_EVERY4, CMP_FULL)


@dataclass(frozen=True)
class Params:
    """Immutable parameter set.

    `cmp_mode` is carried here so a Params value fully determines the behaviour
    of KeyGen/Encaps/Decaps.  Use `.with_cmp(...)` to get the sibling preset
    with the other comparison mode.
    """

    name: str
    n: int
    q: int = 3329
    eta: int = 2
    cmp_mode: str = CMP_EVERY4
    # Compression of v is only a stretch goal; None means "store full uint16".
    # Kept here so the parameter exists and is documented, per the brief.
    d_v: int | None = None

    def __post_init__(self) -> None:
        # Validate loudly: a bad preset must fail at construction, not deep
        # inside the attack where it would be hard to diagnose.
        if self.cmp_mode not in _VALID_CMP_MODES:
            raise ValueError(
                f"cmp_mode must be one of {_VALID_CMP_MODES}, got {self.cmp_mode!r}"
            )
        if self.n % 2 != 0:
            raise ValueError(f"n must be even (ring uses X^(n/2)); got n={self.n}")
        if self.q <= 2 * self.eta:
            raise ValueError("q too small for the noise range")

    # ---- derived ring quantities -------------------------------------------

    @property
    def half_n(self) -> int:
        """n/2: the exponent of the middle term of f = X^n - X^(n/2) + 1."""
        return self.n // 2

    @property
    def q2(self) -> int:
        """round(q/2), rounded half-UP = (q+1)//2.

        This is the scaling factor for a message bit: encode places a 1-bit at
        the pole Q2.  For q = 3329 this is 1665.  (The *decode* rule is
        symmetric about q/2 and does not depend on this choice; see pke.py.)
        """
        return (self.q + 1) // 2

    @property
    def q4(self) -> int:
        """round(q/4) = distance from a pole to the nearest decode boundary.

        For q = 3329 this is 832.  Used by the bounded attack variant to center
        its search window, and as the single-coefficient correctness margin
        (decode is correct iff |noise| < q/4).
        """
        return round(self.q / 4)

    # ---- derived ECC quantities --------------------------------------------
    #
    # Shortened extended Hamming SECDED code of length n:
    #   * r "address" (Hamming) parity bits,
    #   * 1 overall parity bit (the "extended" bit) giving double-error DETECT,
    #   * k = n - r - 1 data bits.
    #
    # r must be large enough that the r address bits can index every one of the
    # n coordinates of a length-n extended codeword, i.e. 2^r >= n.
    #
    # NOTE (logged in DEV_LOG.md, stage 1): the brief's prose says "2^r > n",
    # but the explicit target values k = 57 / 88 / 120 only arise from the
    # standard rule 2^r >= n.  We use >= and assert the k values below.

    @property
    def r(self) -> int:
        """Number of Hamming (address) parity bits: smallest r with 2^r >= n."""
        r = 0
        while (1 << r) < self.n:
            r += 1
        return r

    @property
    def k(self) -> int:
        """Number of data (message) bits = n - r - 1."""
        return self.n - self.r - 1

    # ---- derived serialization quantities ----------------------------------

    @property
    def coeff_bytes(self) -> int:
        """Bytes per coefficient: uint16 little-endian = 2."""
        return 2

    @property
    def poly_bytes(self) -> int:
        """Bytes to serialize one ring element (u or v)."""
        return self.n * self.coeff_bytes

    @property
    def ct_bytes(self) -> int:
        """Total ciphertext length = ser(u) || ser(v) = 4n bytes."""
        return 2 * self.poly_bytes

    # ---- helpers ------------------------------------------------------------

    def with_cmp(self, cmp_mode: str) -> "Params":
        """Return an identical preset but with a different comparison mode.

        Handy for the fix tests, which run the same key material under both the
        buggy ("every4") and fixed ("full") comparison.
        """
        return Params(
            name=self.name,
            n=self.n,
            q=self.q,
            eta=self.eta,
            cmp_mode=cmp_mode,
            d_v=self.d_v,
        )


# ---- presets ---------------------------------------------------------------
# Default comparison mode is the BUG, because the primary job of this project is
# to demonstrate the vulnerability; the fix tests flip to "full" explicitly.

MINI64 = Params(name="MiniAmoeba-64", n=64)
MINI96 = Params(name="MiniAmoeba-96", n=96)
MINI128 = Params(name="MiniAmoeba-128", n=128)

PRESETS: dict[int, Params] = {p.n: p for p in (MINI64, MINI96, MINI128)}


def preset(n: int, cmp_mode: str = CMP_EVERY4) -> Params:
    """Look up a preset by n and optionally override the comparison mode."""
    if n not in PRESETS:
        raise KeyError(f"no preset for n={n}; available: {sorted(PRESETS)}")
    p = PRESETS[n]
    return p if cmp_mode == p.cmp_mode else p.with_cmp(cmp_mode)


# Sanity-check the ECC arithmetic the moment this module is imported: the
# brief pins these exact values, so a regression here must be impossible to
# miss.  (These are the values that force 2^r >= n rather than > n.)
_EXPECTED_K = {64: 57, 96: 88, 128: 120}
for _n, _p in PRESETS.items():
    assert _p.k == _EXPECTED_K[_n], (
        f"ECC mismatch for n={_n}: got k={_p.k} (r={_p.r}), "
        f"expected k={_EXPECTED_K[_n]}"
    )
del _n, _p
