"""The underlying public-key encryption scheme (the "PKE" inside the KEM).

KeyGen:  a <- U(R_q) from a seed;  s, e <- CBD_eta;  b = a*s + e.
Enc:     r, e1, e2 <- CBD_eta (from coins);  w = ECC.encode(m);
         u = a*r + e1;   v = b*r + e2 + Q2 * w.
Dec:     x = v - u*s;   w'_i = decode_bit(x_i);   (m', status) = ECC.decode(w').

DECODE RULE (documented exactly, because the attack is derived from it)
----------------------------------------------------------------------
With x_i in [0, q):
        decode_bit(x_i) = round(2*x_i / q) mod 2 = ((4*x_i + q) // (2*q)) mod 2
For q = 3329 this is precisely  "bit 1  <=>  833 <= x_i <= 2496".
The rule is symmetric about q/2 and does NOT depend on Q2 = round(q/2) = 1665;
Q2 only places the bit-1 pole during encoding.  The single-coefficient decode
is correct as long as the noise |delta_i| < q/4 = 832.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import hashing, ring
from .ecc import HammingSECDED
from .params import Params


# ---- small per-n cache of the ECC object (construction is not free) --------
_CODE_CACHE: dict[int, HammingSECDED] = {}


def get_code(p: Params) -> HammingSECDED:
    code = _CODE_CACHE.get(p.n)
    if code is None:
        code = HammingSECDED(p)
        _CODE_CACHE[p.n] = code
    return code


# ---- sampling --------------------------------------------------------------


def cbd_bytes_len(p: Params) -> int:
    """Bytes of randomness consumed by one CBD sample of n coefficients.

    Each coefficient uses 2*eta bits (eta bits '+' and eta bits '-'), so the
    whole vector needs n*2*eta bits = n*eta/4 bytes."""
    nbits = p.n * 2 * p.eta
    return (nbits + 7) // 8


def cbd(buf: bytes, p: Params) -> np.ndarray:
    """Centered binomial distribution CBD_eta -> n coefficients in [-eta, eta].

    coeff = (sum of first eta bits) - (sum of next eta bits).
    """
    need = cbd_bytes_len(p)
    if len(buf) < need:
        raise ValueError(f"CBD needs {need} bytes, got {len(buf)}")
    bits = np.unpackbits(np.frombuffer(buf[:need], dtype=np.uint8))
    bits = bits[: p.n * 2 * p.eta].reshape(p.n, 2 * p.eta)
    plus = bits[:, : p.eta].sum(axis=1)
    minus = bits[:, p.eta :].sum(axis=1)
    return (plus.astype(np.int64) - minus.astype(np.int64))


def sample_uniform_a(seed: bytes, p: Params) -> np.ndarray:
    """Expand a public uniform ring element a in R_q from a 32-byte seed.

    Rejection sampling of 12-bit values < q from a SHAKE256 stream; deterministic
    in the seed so that pk can store just the seed.
    """
    out = np.empty(p.n, dtype=np.int64)
    filled = 0
    counter = 0
    while filled < p.n:
        block = hashing.expand_a_bytes(seed + counter.to_bytes(2, "little"), 2 * p.n * 3)
        vals = np.frombuffer(block, dtype="<u2").astype(np.int64) & 0x0FFF  # 12 bits
        vals = vals[vals < p.q]
        take = min(p.n - filled, vals.shape[0])
        out[filled : filled + take] = vals[:take]
        filled += take
        counter += 1
    return out


# ---- keys ------------------------------------------------------------------


@dataclass
class PublicKey:
    seed_a: bytes          # 32-byte seed from which `a` is expanded
    b: np.ndarray          # b = a*s + e, in [0, q)
    a: np.ndarray          # cached expansion of seed_a (not serialized separately)


@dataclass
class SecretKey:
    s: np.ndarray          # the secret, coefficients in [-eta, eta]
    pk: PublicKey
    h_pk: bytes            # H(pk) precomputed
    z: bytes               # 32-byte implicit-rejection seed


def serialize_pk(pk: PublicKey, p: Params) -> bytes:
    """Canonical byte encoding of the public key: seed_a || ser(b)."""
    from .serialize import ser_poly
    return pk.seed_a + ser_poly(pk.b % p.q, p)


def keygen(p: Params, rng: np.random.Generator) -> tuple[PublicKey, SecretKey]:
    """Generate a keypair from a numpy Generator (reproducible)."""
    seed_a = rng.bytes(32)
    a = sample_uniform_a(seed_a, p)
    s = cbd(rng.bytes(cbd_bytes_len(p)), p)
    e = cbd(rng.bytes(cbd_bytes_len(p)), p)
    b = ring.add(ring.mul(a, s, p), e, p)
    z = rng.bytes(32)

    pk = PublicKey(seed_a=seed_a, b=b, a=a)
    h_pk = hashing.H(serialize_pk(pk, p))
    sk = SecretKey(s=s % p.q, pk=pk, h_pk=h_pk, z=z)
    return pk, sk


# ---- decode rule -----------------------------------------------------------


def decode_bit(x: int, p: Params) -> int:
    """Decode a single coefficient x in [0,q) to a message bit.

    round(2x/q) mod 2, computed with pure integer arithmetic.
    """
    return int(((4 * (x % p.q) + p.q) // (2 * p.q)) % 2)


def decode_bits(x_coeffs: np.ndarray, p: Params) -> np.ndarray:
    """Vectorized decode rule over a coefficient vector -> 0/1 array."""
    x = np.asarray(x_coeffs, dtype=np.int64) % p.q
    return (((4 * x + p.q) // (2 * p.q)) % 2).astype(np.uint8)


# ---- encryption / decryption ----------------------------------------------


def enc(pk: PublicKey, msg_bits: np.ndarray, coins: bytes, p: Params) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic encryption with explicit coins; returns (u, v) in [0, q)."""
    code = get_code(p)
    cb = cbd_bytes_len(p)
    if len(coins) < 3 * cb:
        raise ValueError(f"need {3*cb} coin bytes, got {len(coins)}")
    r = cbd(coins[0:cb], p)
    e1 = cbd(coins[cb : 2 * cb], p)
    e2 = cbd(coins[2 * cb : 3 * cb], p)

    w = code.encode(msg_bits).astype(np.int64)  # n bits
    u = ring.add(ring.mul(pk.a, r, p), e1, p)
    v = ring.add(ring.add(ring.mul(pk.b, r, p), e2, p), (p.q2 * w) % p.q, p)
    return u, v


def coins_len(p: Params) -> int:
    """Number of coin bytes Enc consumes (for r, e1, e2)."""
    return 3 * cbd_bytes_len(p)


def dec(sk: SecretKey, u: np.ndarray, v: np.ndarray, p: Params) -> tuple[np.ndarray, str]:
    """Decrypt to (message bits, ECC status)."""
    code = get_code(p)
    x = ring.sub(v, ring.mul(u, sk.s, p), p)  # x = v - u*s, in [0, q)
    wprime = decode_bits(x, p)
    return code.decode(wprime)


def decrypt_x(sk: SecretKey, u: np.ndarray, v: np.ndarray, p: Params) -> np.ndarray:
    """Expose x = v - u*s (for tests / attack-side reasoning). Not secret-leaking
    beyond what Dec already uses; the attack itself never calls this."""
    return ring.sub(v, ring.mul(u, sk.s, p), p)
