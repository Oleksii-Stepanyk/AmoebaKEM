"""Tests for the experiment tooling: the theory estimate, output safety, metadata."""

import csv
import json
import math

import pytest

from attack.pc_attack import noise_window
from experiments import fix_report, run_stats
from experiments.meta import write_section
from mini_amoeba.params import MINI64, MINI96, MINI128

PRESETS = [MINI64, MINI96, MINI128]


# ---- theory_queries: pin the accounting -------------------------------------

@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_theory_formula_is_log2_window_plus_two_for_every_variant(p):
    """per-equation cost = log2(window) + 2 boundary probes, SAME overhead for all
    variants.  (The old formula charged naive +1, making naive over-run the
    estimate by ~9% while bounded matched -- see DEV_LOG, post-review fix 1.)"""
    n_eq = 100
    naive = run_stats.theory_queries(n_eq, "naive", p)
    assert naive == pytest.approx(n_eq * (math.log2(p.q // 2) + 2))
    for variant in ("bounded", "early-stop"):
        got = run_stats.theory_queries(n_eq, variant, p)
        assert got == pytest.approx(n_eq * (math.log2(2 * noise_window(p)) + 2))
    # linear in the number of equations
    assert run_stats.theory_queries(2 * n_eq, "naive", p) == pytest.approx(2 * naive)


@pytest.mark.parametrize("variant", ["naive", "bounded"])
def test_measured_cost_per_equation_matches_theory(variant):
    """Real attack on one key: queries / equations-collected within 3% of the
    theoretical per-equation cost.  The ~9% naive gap would fail this."""
    p = MINI64
    o = run_stats.run_one_key(p, variant, key_seed=20261205)
    assert o.success
    measured = o.queries / o.eq_collected
    theory = run_stats.theory_queries(1, variant, p)
    assert abs(measured - theory) / theory < 0.03


# ---- never overwrite an earlier run -----------------------------------------

def test_run_stats_refuses_to_overwrite(tmp_path):
    (tmp_path / "per_key.csv").write_text("precious")
    with pytest.raises(SystemExit):
        run_stats.main(["--n", "64", "--keys", "1", "--variants", "early-stop",
                        "--out", str(tmp_path)])
    assert (tmp_path / "per_key.csv").read_text() == "precious"


def test_fix_report_refuses_to_overwrite(tmp_path):
    (tmp_path / "fix_summary.csv").write_text("precious")
    with pytest.raises(SystemExit):
        fix_report.main(["--n", "64", "--keys", "1", "--out", str(tmp_path)])
    assert (tmp_path / "fix_summary.csv").read_text() == "precious"


# ---- fix_report output + metadata -------------------------------------------

def test_fix_report_writes_csvs_and_metadata(tmp_path):
    fix_report.main(["--n", "64", "--keys", "2", "--seed", "7", "--out", str(tmp_path)])
    with open(tmp_path / "fix_summary.csv") as f:
        (row,) = list(csv.DictReader(f))
    assert int(row["blind_accepted_full"]) == 0 and int(row["blind_tested_full"]) > 0
    assert float(row["blind_accept_rate_every4"]) == 1.0          # the bug, contrast
    assert int(row["attack_refused_cleanly"]) == 2
    assert int(row["honest_total"]) == int(row["honest_correct_full"]) \
        == int(row["honest_identical_buggy_fixed"]) == 40
    with open(tmp_path / "fix_per_key.csv") as f:
        assert len(list(csv.DictReader(f))) == 2
    md = json.loads((tmp_path / "metadata.json").read_text())["fix_report"]
    assert md["master_seed"] == 7 and md["keys"] == 2
    assert {"python", "packages", "git_commit"} <= set(md)


def test_run_stats_writes_metadata_and_tools_share_one_file(tmp_path):
    run_stats.main(["--n", "64", "--keys", "1", "--seed", "3", "--variants", "early-stop",
                    "--out", str(tmp_path)])
    fix_report.main(["--n", "64", "--keys", "1", "--seed", "4", "--out", str(tmp_path)])
    md = json.loads((tmp_path / "metadata.json").read_text())
    assert md["run_stats"]["master_seed"] == 3      # not clobbered by fix_report
    assert md["fix_report"]["master_seed"] == 4


def test_write_section_merges(tmp_path):
    write_section(str(tmp_path), "a", {"x": 1})
    write_section(str(tmp_path), "b", {"x": 2})
    md = json.loads((tmp_path / "metadata.json").read_text())
    assert md["a"]["x"] == 1 and md["b"]["x"] == 2
