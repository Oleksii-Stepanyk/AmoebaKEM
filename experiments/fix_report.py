"""Explicit bonus (fix) results, printed as numbers rather than hidden in tests.

For a configurable number of keys, reports under cmp_mode='full':
  * accept rate of blind-byte-modified (no-flip) ciphertexts  -> must be 0,
  * the attack outcome on every key                           -> must refuse cleanly,
  * honest Encaps/Decaps correctness                          -> must be 100%,
and, as a contrast, that the SAME modifications ARE accepted under the buggy
every4 mode.

Default is a modest 10 keys (seconds); pass --keys 100 for the figures used in
the report.  Outputs (in --out, default results/):
    fix_per_key.csv   one row per (n, key)
    fix_summary.csv   one row per n (the totals printed to the console)
    metadata.json     a "fix_report" section (seed, keys, versions, git commit)
A new run never overwrites an earlier one unless --overwrite is given.

Usage:  python -m experiments.fix_report --keys 100 --seed 1 --out results
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np

from attack.oracle import DecapsOracle, blind_v_coeffs
from experiments.meta import check_not_overwriting, write_section
from attack.pc_attack import recover_secret
from mini_amoeba import kem, pke
from mini_amoeba.ecc import STATUS_FAIL
from mini_amoeba.params import CMP_FULL, preset
from mini_amoeba.serialize import deser_ct, ser_ct

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

PER_KEY_FIELDS = [
    "n", "key_index", "seed",
    "blind_tested_full", "blind_accepted_full",      # accept rate under the FIX
    "blind_tested_every4", "blind_accepted_every4",  # same ciphertexts under the BUG
    "attack_refused", "attack_queries",              # attack on the fixed oracle
    "honest_total", "honest_correct_full",           # Decaps_full(Encaps) == K
    "honest_identical_buggy_fixed",                  # Decaps_every4 == Decaps_full == K
]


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
    ap.add_argument("--out", default=RESULTS_DIR,
                    help="output directory (default: results/)")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace fix_per_key.csv / fix_summary.csv already in --out")
    args = ap.parse_args(argv)

    check_not_overwriting(args.out, ["fix_per_key.csv", "fix_summary.csv"], args.overwrite)
    os.makedirs(args.out, exist_ok=True)

    print(f"[fix_report] seed={args.seed} keys={args.keys} n={args.n}")
    master = np.random.default_rng(args.seed)
    per_key_rows: list[dict] = []
    summary_rows: list[dict] = []

    for n in args.n:
        p_bug = preset(n)                 # every4
        p_fix = p_bug.with_cmp(CMP_FULL)  # full
        targets = blind_v_coeffs(p_bug)   # coords an attacker would modify

        tot = dict.fromkeys(PER_KEY_FIELDS[3:], 0)

        for ki in range(args.keys):
            seed = int(master.integers(0, 2**63 - 1))
            rng = np.random.default_rng(seed)
            pk, sk = pke.keygen(p_fix, rng)
            m = rng.integers(0, 2, size=p_fix.k, dtype=np.uint8)
            ct, _ = kem.encaps_with_m(pk, m, p_fix)
            row = dict.fromkeys(PER_KEY_FIELDS[3:], 0)
            row.update(n=n, key_index=ki, seed=seed)

            # (a) blind modifications: accept rate under full vs every4
            for j in targets:
                cand = _no_flip_mod(ct, sk, m, j, p_fix)
                if cand is None:
                    continue
                acc_key = kem.expected_accept_key(m, cand)
                row["blind_tested_full"] += 1
                row["blind_tested_every4"] += 1
                row["blind_accepted_full"] += int(kem.decaps(sk, cand, p_fix) == acc_key)
                row["blind_accepted_every4"] += int(kem.decaps(sk, cand, p_bug) == acc_key)

            # (b) attack outcome under full: must refuse cleanly (ValueError), 0 queries
            oracle = DecapsOracle(sk, p_fix)
            try:
                recover_secret(pk, oracle, p_fix, variant="bounded", rng=rng)
            except ValueError:
                row["attack_refused"] = 1
            row["attack_queries"] = oracle.query_count

            # (c) honest correctness under full, and identical K buggy vs fixed
            for _ in range(20):
                ct_h, K = kem.encaps(pk, p_fix, rng)
                k_full = kem.decaps(sk, ct_h, p_fix)
                k_bug = kem.decaps(sk, ct_h, p_bug)
                row["honest_total"] += 1
                row["honest_correct_full"] += int(k_full == K)
                row["honest_identical_buggy_fixed"] += int(k_full == K and k_bug == K)

            per_key_rows.append(row)
            for f in tot:
                tot[f] += row[f]

        # a refusal only counts as "clean" if it spent no oracle queries
        clean = sum(r["attack_refused"] and r["attack_queries"] == 0
                    for r in per_key_rows if r["n"] == n)
        summary = {"n": n, "keys": args.keys, **tot, "attack_refused_cleanly": clean}
        summary["blind_accept_rate_full"] = (
            tot["blind_accepted_full"] / tot["blind_tested_full"] if tot["blind_tested_full"] else float("nan"))
        summary["blind_accept_rate_every4"] = (
            tot["blind_accepted_every4"] / tot["blind_tested_every4"] if tot["blind_tested_every4"] else float("nan"))
        summary_rows.append(summary)

        print(f"\n  n={n}:")
        print(f"    blind-mod accept rate  full  : {tot['blind_accepted_full']}/{tot['blind_tested_full']} = "
              f"{summary['blind_accept_rate_full']:.3f}   (target 0)")
        print(f"    blind-mod accept rate  every4: {tot['blind_accepted_every4']}/{tot['blind_tested_every4']} = "
              f"{summary['blind_accept_rate_every4']:.3f}   (the bug, for contrast)")
        print(f"    attack refused cleanly (0 queries): {clean}/{args.keys}")
        print(f"    honest Encaps/Decaps agree (full)   : {tot['honest_correct_full']}/{tot['honest_total']}")
        print(f"    honest K identical buggy == fixed   : {tot['honest_identical_buggy_fixed']}/{tot['honest_total']}")

    pk_path = os.path.join(args.out, "fix_per_key.csv")
    with open(pk_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PER_KEY_FIELDS)
        w.writeheader()
        w.writerows(per_key_rows)
    sm_path = os.path.join(args.out, "fix_summary.csv")
    with open(sm_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    md_path = write_section(args.out, "fix_report", {
        "master_seed": args.seed, "keys": args.keys, "n": args.n,
        "seed_derivation": "per-key seed = master.integers(0, 2**63-1) drawn sequentially "
                           "over (n, key) from np.random.default_rng(master_seed)",
    })
    print(f"\n[fix_report] wrote {pk_path}, {sm_path} and {md_path}")


if __name__ == "__main__":
    main()
