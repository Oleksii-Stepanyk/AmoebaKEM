"""Step-by-step console demo of the kem-02-1 bug and the key-recovery attack.

Designed for a ~2-minute screen recording: n = 64, a single key, all seeds
printed.  Run:  python demo.py
"""

from __future__ import annotations

import numpy as np

from attack.oracle import DecapsOracle, blind_v_coeffs
from attack.pc_attack import (
    HonestProbe,
    b_const,
    find_delta_star,
    noise_window,
    recover_secret,
    recovered_error,
    validate_recovery,
)
from mini_amoeba import kem, pke, ring
from mini_amoeba.params import CMP_FULL, preset

SEED = 2024


def rule(title: str) -> None:
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def main() -> None:
    p = preset(64)  # buggy "every4" mode
    print(f"MiniAmoeba demo | preset={p.name} n={p.n} q={p.q} eta={p.eta} "
          f"k={p.k} cmp_mode={p.cmp_mode}")
    print(f"master seed = {SEED} (everything below is reproducible)")

    rule("1. KeyGen (attacker will only ever see pk + an oracle)")
    rng = np.random.default_rng(SEED)
    pk, sk = pke.keygen(p, rng)
    print(f"  public b[:6]   = {pk.b[:6].tolist()}")
    print(f"  SECRET s[:6]   = {ring.center(sk.s, p)[:6].tolist()}   <- goal: recover this")
    oracle = DecapsOracle(sk, p)

    rule("2. The bug: which ciphertext bytes does cmp() actually check?")
    B = blind_v_coeffs(p)
    print(f"  ciphertext length = {p.ct_bytes} bytes; cmp('every4') checks only "
          f"{p.ct_bytes // 4} of them (index % 4 == 0)")
    print(f"  => blind v-coefficients (freely modifiable): {len(B)} of {p.n} "
          f"(odd indices) e.g. {B[:8]}")

    rule("3. Pilot + probe on ONE blind coordinate (the plaintext-checking oracle)")
    m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
    probe = HonestProbe(oracle, pk, p, m)
    pilot, i = B[0], B[1]
    print(f"  pilot coordinate p = {pilot} (add Q2={p.q2} -> guaranteed 1-bit flip, SECDED corrects)")
    print(f"  probing coordinate i = {i}, true message bit w[i] = {int(probe.w[i])}")
    for d in (0, 400, 800, 850, 900, p.q // 2):
        print(f"    Delta={d:4d} -> oracle {'ACCEPT' if probe.accepts(pilot, i, d) else 'reject'}")
    dstar, _ = find_delta_star(probe, pilot, i, "bounded", p)
    x_i = (b_const(int(probe.w[i])) - dstar) % p.q
    print(f"  smallest flipping Delta* = {dstar}  ->  x_i = (B[{int(probe.w[i])}] - Delta*) "
          f"mod q = {x_i}")
    print(f"  one linear equation:  (u*s)_{i} = (v_{i} - x_i) mod q = "
          f"{(int(probe.v[i]) - x_i) % p.q}")

    rule("4. Full key recovery (uses pk + oracle ONLY, never sk)")
    oracle.reset_count()
    res = recover_secret(pk, oracle, p, variant="bounded",
                         rng=np.random.default_rng(SEED + 1))
    print(f"  honest ciphertexts used : {res.cts_used}")
    print(f"  linear equations        : {res.n_equations}")
    print(f"  oracle queries          : {res.queries}")
    print(f"  recovered s[:6]         = {res.s[:6].tolist()}")
    print(f"  true      s[:6]         = {ring.center(sk.s, p)[:6].tolist()}")
    exact = bool(np.array_equal(res.s, ring.center(sk.s, p)))
    print(f"  EXACT MATCH             : {exact}")
    e = recovered_error(pk, res.s, p)
    print(f"  check e=b-a*s in [-eta,eta]: max|e| = {int(np.abs(e).max())} (eta={p.eta})")
    ok = validate_recovery(pk, res.s, p, np.random.default_rng(SEED + 2))
    print(f"  rebuilt key decapsulates 10 fresh encaps to same K: {ok}")

    rule("5. The fix: cmp_mode='full' (constant-time full comparison)")
    pf = p.with_cmp(CMP_FULL)
    _, skf = pke.keygen(pf, np.random.default_rng(SEED))
    oraclef = DecapsOracle(skf, pf)
    print(f"  blind coordinates under 'full': {blind_v_coeffs(pf)}  (none)")
    try:
        recover_secret(pk, oraclef, pf, variant="bounded",
                       rng=np.random.default_rng(SEED + 3))
        print("  attack returned (UNEXPECTED)")
    except ValueError as exc:
        print(f"  attack refuses cleanly: ValueError({exc})")
        print(f"  oracle queries spent on the impossible attack: {oraclef.query_count}")

    print("\nDone.")


if __name__ == "__main__":
    main()
