"""Explicit bonus (fix) results, printed as numbers rather than hidden in tests.

For a configurable number of keys, reports under cmp_mode='full':
  * accept rate of blind-byte-modified (no-flip) ciphertexts  -> must be 0,
  * the attack outcome on every key                           -> must refuse cleanly,
  * honest Encaps/Decaps correctness                          -> must be 100%,
and, as a contrast, that the SAME modifications ARE accepted under the buggy
every4 mode.

This deliberately uses a modest key count (default 10) so it runs in seconds;
the full 100-key figures come from `python -m experiments.run_stats`.

Usage:  python -m experiments.fix_report --keys 10 --seed 1
"""

from __future__ import annotations

import argparse

import numpy as np

from attack.oracle import DecapsOracle, blind_v_coeffs
from attack.pc_attack import recover_secret
from mini_amoeba import kem, pke
from mini_amoeba.ecc import STATUS_FAIL
from mini_amoeba.params import CMP_FULL, preset
from mini_amoeba.serialize import deser_ct, ser_ct


def _modify_v_coeff(ct, j, delta, p):
    u, v = deser_ct(ct, p)
    v = v.copy()
    v[j] = (v[j] + delta) % p.q
    return ser_ct(u, v, p)


def _no_flip_mod(ct, sk, m, j, p):
    """Return a ciphertext with coeff j of v changed WITHOUT flipping bit j, or
    None if no small shift leaves the message intact."""
    for delta in (2, 4, 6, 8):
        cand = _modify_v_coeff(ct, j, delta, p)
        u, v = deser_ct(cand, p)
        mprime, status = pke.dec(sk, u, v, p)
        if status != STATUS_FAIL and np.array_equal(mprime, m):
            return cand
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[64, 96, 128])
    ap.add_argument("--keys", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)

    print(f"[fix_report] seed={args.seed} keys={args.keys} n={args.n}")
    master = np.random.default_rng(args.seed)

    for n in args.n:
        p_bug = preset(n)                 # every4
        p_fix = p_bug.with_cmp(CMP_FULL)  # full
        targets = blind_v_coeffs(p_bug)   # coords an attacker would modify

        full_accepts = full_total = 0
        bug_accepts = bug_total = 0
        attack_clean = 0
        honest_ok = honest_total = 0

        for _ in range(args.keys):
            seed = int(master.integers(0, 2**63 - 1))
            rng = np.random.default_rng(seed)
            pk, sk = pke.keygen(p_fix, rng)
            m = rng.integers(0, 2, size=p_fix.k, dtype=np.uint8)
            ct, _ = kem.encaps_with_m(pk, m, p_fix)

            # (a) blind modifications: accept rate under full vs every4
            for j in targets:
                cand = _no_flip_mod(ct, sk, m, j, p_fix)
                if cand is None:
                    continue
                acc_key = kem.expected_accept_key(m, cand)
                full_total += 1
                bug_total += 1
                if kem.decaps(sk, cand, p_fix) == acc_key:
                    full_accepts += 1
                if kem.decaps(sk, cand, p_bug) == acc_key:
                    bug_accepts += 1

            # (b) attack outcome under full: must refuse cleanly (ValueError)
            oracle = DecapsOracle(sk, p_fix)
            try:
                recover_secret(pk, oracle, p_fix, variant="bounded", rng=rng)
                outcome = "RETURNED (bad!)"
            except ValueError:
                outcome = "refused"
                if oracle.query_count == 0:
                    attack_clean += 1

            # (c) honest correctness under full
            for _ in range(20):
                ct_h, K = kem.encaps(pk, p_fix, rng)
                honest_total += 1
                honest_ok += int(kem.decaps(sk, ct_h, p_fix) == K)

        print(f"\n  n={n}:")
        print(f"    blind-mod accept rate  full  : {full_accepts}/{full_total} = "
              f"{(full_accepts/full_total if full_total else 0):.3f}   (target 0)")
        print(f"    blind-mod accept rate  every4: {bug_accepts}/{bug_total} = "
              f"{(bug_accepts/bug_total if bug_total else 0):.3f}   (the bug, for contrast)")
        print(f"    attack refused cleanly (0 queries): {attack_clean}/{args.keys}")
        print(f"    honest Encaps/Decaps agree        : {honest_ok}/{honest_total}")


if __name__ == "__main__":
    main()
