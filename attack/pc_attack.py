"""The plaintext-checking key-recovery attack against the kem-02-1 bug.

INPUTS: the public key and a DecapsOracle only.  The secret key is never passed
in and never touched (enforced by the function signatures and a test).

IDEA (see DEV_LOG.md for the full derivation)
---------------------------------------------
For an honest ciphertext the attacker built (so it knows m, u, v and the true
codeword w = encode(m)):

  * PILOT: add Q2 to a blind coefficient v[p] -> guaranteed single bit flip,
    which SECDED corrects.  This "pins" exactly one error into the word.
  * PROBE: add Delta to another blind coefficient v[i].  The oracle ACCEPTS iff
    bit i did NOT flip (1 error total, corrected -> same m -> re-encryption
    matches on the checked bytes), and REJECTS iff bit i flipped (2 errors ->
    SECDED detects -> implicit rejection).
  * Binary-search the smallest flipping Delta* (a single monotone step).  From
    the decode rule,  x_i = (B[w_i] - Delta*) mod q,  with B[0]=833, B[1]=2497.

Each probe yields one linear equation over Z_q:
      (u*s)_i = (v_i - x_i) mod q      <->   M(u)[i, :] . s = v_i - x_i
where v_i is the ORIGINAL honest coefficient and i != p (attack pin #1).
Collect equations from several honest ciphertexts until rank == n, then solve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mini_amoeba import hashing, kem, ring
from mini_amoeba.params import Params
from mini_amoeba.pke import PublicKey, SecretKey, get_code, serialize_pk
from mini_amoeba.serialize import deser_ct, ser_ct

from .linalg_modq import rank_modq, solve_modq
from .oracle import DecapsOracle, blind_v_coeffs

# Decode-boundary constants (the first value of the FLIPPED band above each pole).
_B_FLIP = {0: 833, 1: 2497}


def b_const(bit: int) -> int:
    return _B_FLIP[int(bit)]


def noise_window(p: Params) -> int:
    """Half-width W of the bounded search window around q/4.

    Justification: delta_i = (e*r + e2 - e1*s)_i is a sum of ~2n zero-mean
    unit-variance products, so std(delta_i) ~= sqrt(2n).  We take
    W = ceil(10*sqrt(2n)) (= 113/139/160 for n=64/96/128), i.e. ~10 standard
    deviations, well above the empirically observed max|noise| of 68/82/96.
    A probe whose Delta* falls outside the window (prob ~ erfc(10/sqrt2), astro-
    nomically small) is caught and retried with the naive full-range search.
    """
    return math.ceil(10 * math.sqrt(2 * p.n))


@dataclass
class AttackResult:
    s: np.ndarray          # recovered secret, centered to [-eta, eta] range
    queries: int           # oracle queries used
    cts_used: int          # honest ciphertexts consumed
    n_equations: int       # linear equations COLLECTED (probes performed)
    rank_reached: int      # rank of the collected system == equations USED (== n on success)
    variant: str
    fallbacks: int         # probes that fell back from bounded to naive search


class HonestProbe:
    """Holds one honest ciphertext (chosen m) and exposes the pilot+probe oracle.

    All crafted ciphertexts are derived from the ORIGINAL honest (u, v) by
    copying, so probes never accumulate and v_i stays the original value.
    """

    def __init__(self, oracle: DecapsOracle, pk: PublicKey, p: Params, m_bits: np.ndarray):
        self.oracle = oracle
        self.pk = pk
        self.p = p
        self.m = np.asarray(m_bits, dtype=np.uint8)
        ct, _ = kem.encaps_with_m(pk, self.m, p)
        self.u, self.v = deser_ct(ct, p)          # attacker's own (known) u, v
        self.w = get_code(p).encode(self.m)        # true codeword bits

    def _craft(self, pilot: int, i: int, delta: int) -> bytes:
        vv = self.v.copy()
        vv[pilot] = (self.v[pilot] + self.p.q2) % self.p.q   # pilot: guaranteed flip
        vv[i] = (self.v[i] + delta) % self.p.q               # probe shift
        return ser_ct(self.u, vv, self.p)

    def accepts(self, pilot: int, i: int, delta: int) -> bool:
        """True iff the oracle accepts (bit i did not flip)."""
        ct = self._craft(pilot, i, delta)
        return self.oracle.query(ct) == kem.expected_accept_key(self.m, ct)


def _bsearch_first_reject(acc, lo: int, hi: int) -> int:
    """Smallest d in (lo, hi] with acc(d) == False, given acc(lo)=True, acc(hi)=False."""
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if acc(mid):
            lo = mid
        else:
            hi = mid
    return hi


def find_delta_star(probe: HonestProbe, pilot: int, i: int, variant: str, p: Params) -> tuple[int, bool]:
    """Return (Delta*, used_fallback)."""
    acc = lambda d: probe.accepts(pilot, i, d)

    if variant == "bounded":
        W = noise_window(p)
        lo = max(0, p.q4 - W)
        hi = min(p.q // 2, p.q4 + W)
        # The window is valid only if it brackets the step: accept at lo, reject at hi.
        if acc(lo) and not acc(hi):
            return _bsearch_first_reject(acc, lo, hi), False
        # Otherwise fall through to the naive search and flag it.

    # naive (also the bounded fallback): full range [0, q/2].
    if not acc(0):
        raise RuntimeError("pilot did not yield an accepting base (unexpected)")
    hi = p.q // 2
    if acc(hi):  # Delta* beyond q/2 (should not happen by theory); widen once.
        hi = p.q - 1
    dstar = _bsearch_first_reject(acc, 0, hi)
    return dstar, (variant == "bounded")


# Which Delta-search width each variant uses.  "early-stop" uses the bounded
# search AND stops the moment the collected system reaches rank n (checked after
# every probe), instead of finishing the current ciphertext's full batch.
_SEARCH_OF = {"naive": "naive", "bounded": "bounded", "early-stop": "bounded"}


def recover_secret(
    pk: PublicKey,
    oracle: DecapsOracle,
    p: Params,
    variant: str = "naive",
    rng: np.random.Generator | None = None,
    max_cts: int = 64,
) -> AttackResult:
    """Recover the secret s using only `pk` and `oracle`.  No secret key here.

    variant in {"naive", "bounded", "early-stop"}:
        naive      - full-range [0, q/2] search; collect every blind probe, check
                     rank after each ciphertext.
        bounded    - narrow window around q/4; otherwise like naive.
        early-stop - bounded search, but stop probing the instant rank == n
                     (checked per probe), minimising collected equations.
    """
    if variant not in _SEARCH_OF:
        raise ValueError(f"unknown variant {variant!r}")
    if rng is None:
        rng = np.random.default_rng()
    B = blind_v_coeffs(p)
    if len(B) < 2:
        raise ValueError("no usable blind coordinates (is cmp_mode='full'?)")

    search = _SEARCH_OF[variant]
    early = variant == "early-stop"
    pilot = B[0]
    rows: list[np.ndarray] = []
    rhs: list[int] = []
    fallbacks = 0
    cts_used = 0
    done = False
    start_queries = oracle.query_count

    while cts_used < max_cts and not done:
        m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
        probe = HonestProbe(oracle, pk, p, m)
        Mu = ring.mul_matrix(probe.u, p)

        for i in B:
            if i == pilot:               # attack pin #1: never probe the pilot
                continue
            dstar, fb = find_delta_star(probe, pilot, i, search, p)
            fallbacks += int(fb)
            x_i = (b_const(int(probe.w[i])) - dstar) % p.q
            rows.append(Mu[i].astype(np.int64))
            rhs.append((int(probe.v[i]) - x_i) % p.q)   # ORIGINAL v_i

            # early-stop: a full-rank system is enough; no point probing further.
            # (rank < n is automatic until we have >= n rows, so only check then.)
            if early and len(rows) >= p.n and rank_modq(np.array(rows, dtype=np.int64), p.q) >= p.n:
                done = True
                break

        cts_used += 1
        if not early and rank_modq(np.array(rows, dtype=np.int64), p.q) >= p.n:
            done = True

    A = np.array(rows, dtype=np.int64)
    rank = rank_modq(A, p.q)
    s = solve_modq(A, np.array(rhs, dtype=np.int64), p.q)
    return AttackResult(
        s=ring.center(s, p),
        queries=oracle.query_count - start_queries,
        cts_used=cts_used,
        n_equations=len(rows),
        rank_reached=rank,
        variant=variant,
        fallbacks=fallbacks,
    )


# ---- validation helpers (use pk only; no secret key) -----------------------


def recovered_error(pk: PublicKey, s: np.ndarray, p: Params) -> np.ndarray:
    """e = b - a*s, centered.  For the true s every coefficient lies in [-eta,eta]."""
    return ring.center(ring.sub(pk.b, ring.mul(pk.a, s, p), p), p)


def rebuild_sk(pk: PublicKey, s: np.ndarray, p: Params, rng: np.random.Generator) -> SecretKey:
    """Build a working decapsulation key from the recovered s.

    The implicit-reject seed z is irrelevant for ciphertexts that ACCEPT, so any
    z works for validating recovery on honest ciphertexts."""
    h_pk = hashing.H(serialize_pk(pk, p))
    return SecretKey(s=np.asarray(s, dtype=np.int64) % p.q, pk=pk, h_pk=h_pk, z=rng.bytes(32))


def validate_recovery(pk: PublicKey, s: np.ndarray, p: Params, rng: np.random.Generator, trials: int = 10) -> bool:
    """Check e in [-eta,eta] AND that a key rebuilt from s decapsulates `trials`
    fresh honest encapsulations to the same K."""
    e = recovered_error(pk, s, p)
    if int(np.abs(e).max()) > p.eta:
        return False
    sk2 = rebuild_sk(pk, s, p, rng)
    for _ in range(trials):
        ct, K = kem.encaps(pk, p, rng)
        if kem.decaps(sk2, ct, p) != K:
            return False
    return True


# ---- diagnostics used by tests and plots -----------------------------------


def oracle_response_curve(probe: HonestProbe, pilot: int, i: int, deltas) -> list[bool]:
    """accept(Delta) for a sequence of Delta values (for the step-function plot
    and the monotonicity test)."""
    return [probe.accepts(pilot, i, int(d)) for d in deltas]
