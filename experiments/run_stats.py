"""Run the attack over many random keys and report success rate + query cost.

Usage (one command, as specified in the brief):
    python -m experiments.run_stats --n 64 96 128 --keys 100 --seed 1

Outputs (under results/):
    results/per_key.csv   one row per (n, variant, key): queries, success, ...
    results/summary.csv   one row per (n, variant): rate, Clopper-Pearson CI,
                          query mean/std/median/min/max, theoretical estimate
It also prints a summary table and every seed used (reproducibility).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta

from attack.oracle import DecapsOracle, blind_v_coeffs
from attack.pc_attack import recover_secret, recovered_error, validate_recovery
from experiments.meta import check_not_overwriting, write_section
from mini_amoeba import pke, ring
from mini_amoeba.params import preset

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def clopper_pearson(successes: int, trials: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided 95% confidence interval for a binomial
    proportion.  Uses the Beta-distribution form; handles the 0 and all-success
    corners explicitly."""
    if trials == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if successes == 0 else beta.ppf(alpha / 2, successes, trials - successes + 1)
    hi = 1.0 if successes == trials else beta.ppf(1 - alpha / 2, successes + 1, trials - successes)
    return float(lo), float(hi)


def theory_queries(n_equations: float, variant: str, p) -> float:
    """Estimate: #equations * (log2(search window) + 2).

    Each probe does a bisection over the search window (naive = q/2; bounded /
    early-stop = 2*W) costing ~log2(window) oracle calls, PLUS exactly 2 boundary
    probes that bracket the step (acc at each end of the window).  Both variants
    pay the same +2 overhead -- the earlier formula wrongly charged naive only +1
    (it forgot the acc(q/2) boundary probe), which is why measured naive exceeded
    the old estimate by ~9% while bounded matched (see DEV_LOG, theory-fix entry).
    """
    from attack.pc_attack import noise_window

    window = (p.q // 2) if variant == "naive" else (2 * noise_window(p))
    overhead = 2
    return n_equations * (math.log2(window) + overhead)


@dataclass
class KeyOutcome:
    n: int
    variant: str
    key_index: int
    seed: int
    success: bool
    queries: int
    cts_used: int
    eq_collected: int   # probes performed
    eq_used: int        # rank of the system == minimal independent equations (== n on success)
    fallbacks: int


def run_one_key(p, variant: str, key_seed: int) -> KeyOutcome:
    rng = np.random.default_rng(key_seed)
    pk, sk = pke.keygen(p, rng)
    oracle = DecapsOracle(sk, p)
    attack_rng = np.random.default_rng(key_seed ^ 0x9E3779B9)
    res = recover_secret(pk, oracle, p, variant=variant, rng=attack_rng)

    exact = bool(np.array_equal(res.s, ring.center(sk.s, p)))
    e_ok = int(np.abs(recovered_error(pk, res.s, p)).max()) <= p.eta
    valid = validate_recovery(pk, res.s, p, np.random.default_rng(key_seed ^ 0x51ED2701))
    success = exact and e_ok and valid

    return KeyOutcome(
        n=p.n, variant=variant, key_index=0, seed=key_seed, success=success,
        queries=res.queries, cts_used=res.cts_used,
        eq_collected=res.n_equations, eq_used=res.rank_reached,
        fallbacks=res.fallbacks,
    )


def summarize(outcomes: list[KeyOutcome], p, variant: str) -> dict:
    trials = len(outcomes)
    succ = sum(o.success for o in outcomes)
    q = [o.queries for o in outcomes]
    lo, hi = clopper_pearson(succ, trials)
    avg_collected = statistics.fmean(o.eq_collected for o in outcomes)
    avg_used = statistics.fmean(o.eq_used for o in outcomes)
    return {
        "n": p.n,
        "variant": variant,
        "keys": trials,
        "successes": succ,
        "success_rate": succ / trials if trials else float("nan"),
        "ci95_low": lo,
        "ci95_high": hi,
        "q_mean": statistics.fmean(q),
        "q_std": statistics.pstdev(q) if trials > 1 else 0.0,
        "q_median": statistics.median(q),
        "q_min": min(q),
        "q_max": max(q),
        "eq_collected_mean": avg_collected,
        "eq_used_mean": avg_used,
        "theory_est": theory_queries(avg_collected, variant, p),
        "fallbacks_total": sum(o.fallbacks for o in outcomes),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="MiniAmoeba attack statistics")
    ap.add_argument("--n", type=int, nargs="+", default=[64, 96, 128])
    ap.add_argument("--keys", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--variants", nargs="+", default=["naive", "bounded", "early-stop"])
    ap.add_argument("--out", default=RESULTS_DIR,
                    help="output directory (default: results/); a new run never "
                         "overwrites an earlier one unless --overwrite is given")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace per_key.csv / summary.csv already in --out")
    args = ap.parse_args(argv)

    check_not_overwriting(args.out, ["per_key.csv", "summary.csv"], args.overwrite)
    os.makedirs(args.out, exist_ok=True)
    master = np.random.default_rng(args.seed)
    print(f"[run_stats] master seed = {args.seed}; keys = {args.keys}; "
          f"n = {args.n}; variants = {args.variants}")

    per_key: list[KeyOutcome] = []
    summaries: list[dict] = []

    for n in args.n:
        p = preset(n)  # every4 (buggy) mode -- the attack target
        assert blind_v_coeffs(p), "preset has no blind coords?!"
        for variant in args.variants:
            # Derive a deterministic, independent seed per key from the master.
            key_seeds = master.integers(0, 2**63 - 1, size=args.keys, dtype=np.int64)
            outcomes = []
            for ki, ks in enumerate(key_seeds):
                o = run_one_key(p, variant, int(ks))
                o.key_index = ki
                outcomes.append(o)
            per_key.extend(outcomes)
            s = summarize(outcomes, p, variant)
            summaries.append(s)
            print(f"  n={n:3d} {variant:10s}: success {s['successes']}/{s['keys']} "
                  f"(rate {s['success_rate']:.3f}, 95% CI [{s['ci95_low']:.3f}, {s['ci95_high']:.3f}]) "
                  f"queries mean={s['q_mean']:.1f} std={s['q_std']:.1f} "
                  f"median={s['q_median']} min={s['q_min']} max={s['q_max']} "
                  f"eq(collected/used)={s['eq_collected_mean']:.1f}/{s['eq_used_mean']:.1f} "
                  f"theory~{s['theory_est']:.0f} fallbacks={s['fallbacks_total']}")

    # write CSVs
    pk_path = os.path.join(args.out, "per_key.csv")
    with open(pk_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "variant", "key_index", "seed", "success", "queries",
                    "cts_used", "eq_collected", "eq_used", "fallbacks"])
        for o in per_key:
            w.writerow([o.n, o.variant, o.key_index, o.seed, int(o.success),
                        o.queries, o.cts_used, o.eq_collected, o.eq_used, o.fallbacks])

    sm_path = os.path.join(args.out, "summary.csv")
    with open(sm_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        w.writeheader()
        for s in summaries:
            w.writerow(s)

    md_path = write_section(args.out, "run_stats", {
        "master_seed": args.seed,
        "keys": args.keys,
        "n": args.n,
        "variants": args.variants,
        "seed_derivation": "per-key seeds drawn in order (n, variant) from "
                           "np.random.default_rng(master_seed).integers(0, 2**63-1, size=keys)",
    })
    print(f"[run_stats] wrote {pk_path}, {sm_path} and {md_path}")


if __name__ == "__main__":
    main()
