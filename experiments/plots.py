"""Plots for the report / video demo.  Reads results/per_key.csv (written by
run_stats) for the query plots, and generates the oracle step-function itself.

Usage:
    python -m experiments.plots            # all plots from existing CSVs
    python -m experiments.run_stats ...    # (run this first to make the CSVs)

Outputs PNGs under results/.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")  # headless backend: write PNGs without a display
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from attack.oracle import DecapsOracle, blind_v_coeffs
from attack.pc_attack import HonestProbe, noise_window, oracle_response_curve
from mini_amoeba import pke
from mini_amoeba.params import preset

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def _load_per_key(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def plot_query_histogram(per_key_rows, out_dir):
    """Histogram of queries per key: one panel per (variant, n), each with its own
    x-range (the variants' distributions are far apart, so a shared axis would
    squash every bar into a sliver)."""
    by_n = defaultdict(lambda: defaultdict(list))
    for r in per_key_rows:
        by_n[int(r["n"])][r["variant"]].append(int(r["queries"]))
    ns = sorted(by_n)
    variants = sorted({v for n in ns for v in by_n[n]})
    fig, axes = plt.subplots(len(variants), len(ns), figsize=(4.5 * len(ns), 2.6 * len(variants)),
                             squeeze=False)
    for row, variant in enumerate(variants):
        for col, n in enumerate(ns):
            ax = axes[row][col]
            qs = by_n[n].get(variant, [])
            ax.hist(qs, bins=min(20, max(5, len(set(qs)))), color=f"C{row}")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.axvline(np.mean(qs), color="k", linestyle="--", linewidth=1)
            ax.set_title(f"{variant}, n = {n}  (mean {np.mean(qs):.0f})", fontsize=10)
            if row == len(variants) - 1:
                ax.set_xlabel("oracle queries per key")
            if col == 0:
                ax.set_ylabel("keys")
    fig.suptitle("Attack cost: queries per key (dashed = mean)")
    fig.tight_layout()
    path = os.path.join(out_dir, "queries_histogram.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_mean_queries_vs_n(per_key_rows, out_dir):
    """Mean queries vs n, one line per variant, with std error bars."""
    agg = defaultdict(lambda: defaultdict(list))
    for r in per_key_rows:
        agg[r["variant"]][int(r["n"])].append(int(r["queries"]))
    fig, ax = plt.subplots(figsize=(6, 4))
    for variant, byn in sorted(agg.items()):
        ns = sorted(byn)
        means = [np.mean(byn[n]) for n in ns]
        stds = [np.std(byn[n]) for n in ns]
        ax.errorbar(ns, means, yerr=stds, marker="o", capsize=4, label=variant)
    ax.set_xlabel("n (ring dimension)")
    ax.set_ylabel("mean oracle queries per key")
    ax.set_title("Attack cost vs n")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, "mean_queries_vs_n.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_oracle_step(out_dir, n=64, seed=12345):
    """Oracle response (accept=1 / reject=0) vs Delta for one coordinate: the
    step function that justifies the binary search.  Generated fresh."""
    p = preset(n)
    rng = np.random.default_rng(seed)
    pk, sk = pke.keygen(p, rng)
    oracle = DecapsOracle(sk, p)
    B = blind_v_coeffs(p)
    pilot, i = B[0], B[1]
    m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
    probe = HonestProbe(oracle, pk, p, m)

    deltas = list(range(0, p.q // 2 + 1, 4))
    resp = oracle_response_curve(probe, pilot, i, deltas)
    y = [1 if a else 0 for a in resp]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.step(deltas, y, where="post")
    ax.axvline(p.q4, color="grey", linestyle="--", label="q/4")
    W = noise_window(p)
    ax.axvspan(p.q4 - W, p.q4 + W, color="orange", alpha=0.15, label="bounded window")
    ax.set_xlabel("Delta added to blind coordinate v[i]")
    ax.set_ylabel("oracle: 1=accept, 0=reject")
    ax.set_yticks([0, 1])
    ax.set_title(f"Oracle response vs Delta (n={n}, one coordinate)")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, "oracle_step.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="plots from <dir>/per_key.csv; PNGs written to <dir>")
    ap.add_argument("--dir", default=RESULTS_DIR,
                    help="results directory holding per_key.csv (default: results/)")
    out = ap.parse_args(argv).dir
    os.makedirs(out, exist_ok=True)
    paths = [plot_oracle_step(out)]
    per_key_path = os.path.join(out, "per_key.csv")
    if os.path.exists(per_key_path):
        rows = _load_per_key(per_key_path)
        paths.append(plot_query_histogram(rows, out))
        paths.append(plot_mean_queries_vs_n(rows, out))
    else:
        print(f"[plots] {per_key_path} not found; run experiments.run_stats first "
              "for the query plots. Generated the oracle step plot only.")
    for pth in paths:
        print(f"[plots] wrote {pth}")


if __name__ == "__main__":
    main()
