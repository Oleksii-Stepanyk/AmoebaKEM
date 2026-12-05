"""Stage-7 tests for the plaintext-checking attack."""

import inspect

import numpy as np
import pytest

from attack import pc_attack
from attack.oracle import DecapsOracle, blind_v_coeffs
from mini_amoeba import pke, ring
from mini_amoeba.params import MINI64, MINI96, MINI128

PRESETS = [MINI64, MINI96, MINI128]


# ---- the attack must never be handed a secret key --------------------------

def test_attack_api_takes_no_secret_key():
    sig = inspect.signature(pc_attack.recover_secret)
    assert "sk" not in sig.parameters
    assert set(sig.parameters) <= {"pk", "oracle", "p", "variant", "rng", "max_cts"}
    # HonestProbe is built from an oracle, not a secret key.
    assert "sk" not in inspect.signature(pc_attack.HonestProbe.__init__).parameters


# ---- pin #3a: oracle response is a single monotone step over [0, q/2] -------

def test_oracle_response_single_monotone_step():
    p = MINI64
    rng = np.random.default_rng(70)
    pk, sk = pke.keygen(p, rng)
    oracle = DecapsOracle(sk, p)
    B = blind_v_coeffs(p)
    pilot = B[0]
    m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
    probe = pc_attack.HonestProbe(oracle, pk, p, m)

    deltas = range(0, p.q // 2 + 1)
    for i in B[1:4]:  # a few probe coordinates
        resp = pc_attack.oracle_response_curve(probe, pilot, i, deltas)
        # monotone non-increasing with exactly one True->False transition:
        transitions = [t for t in range(1, len(resp)) if resp[t] != resp[t - 1]]
        assert resp[0] is True, f"coord {i}: Delta=0 should accept"
        assert resp[-1] is False, f"coord {i}: Delta=q/2 should reject"
        assert len(transitions) == 1, f"coord {i}: expected one step, got {transitions[:5]}"
        t = transitions[0]
        assert all(resp[:t]) and not any(resp[t:])


# ---- exact recovery --------------------------------------------------------

def _run_and_check(p, variant, seed):
    rng = np.random.default_rng(seed)
    pk, sk = pke.keygen(p, rng)
    oracle = DecapsOracle(sk, p)
    res = pc_attack.recover_secret(pk, oracle, p, variant=variant, rng=np.random.default_rng(seed + 1))
    # exact match against the real secret (test may look at sk; the attack did not)
    assert np.array_equal(res.s, ring.center(sk.s, p)), "recovered s != true s"
    # independent validation that uses only pk
    assert pc_attack.validate_recovery(pk, res.s, p, np.random.default_rng(seed + 2))
    e = pc_attack.recovered_error(pk, res.s, p)
    assert int(np.abs(e).max()) <= p.eta
    return res


def test_recovery_n64_naive():
    res = _run_and_check(MINI64, "naive", seed=71)
    assert res.queries > 0 and res.cts_used >= 1


def test_recovery_n64_bounded():
    res = _run_and_check(MINI64, "bounded", seed=72)
    assert res.fallbacks == 0  # window should bracket every step for n=64


def test_recovery_n64_early_stop():
    res = _run_and_check(MINI64, "early-stop", seed=73)
    # early-stop stops the moment the system is full rank, so it collects the
    # minimum number of equations: rank == n, and collected is barely above n.
    assert res.rank_reached == MINI64.n
    assert res.n_equations >= MINI64.n
    assert res.n_equations < 2 * MINI64.n  # much less than the ~1.5n of full collect


def test_early_stop_collects_fewer_than_bounded():
    """Same key: early-stop must collect fewer equations (and <= queries) than
    the full-collect bounded variant."""
    p = MINI64
    rng = np.random.default_rng(74)
    pk, sk = pke.keygen(p, rng)
    from attack.oracle import DecapsOracle

    r_bounded = pc_attack.recover_secret(
        pk, DecapsOracle(sk, p), p, variant="bounded", rng=np.random.default_rng(1))
    r_early = pc_attack.recover_secret(
        pk, DecapsOracle(sk, p), p, variant="early-stop", rng=np.random.default_rng(1))
    assert r_early.n_equations < r_bounded.n_equations
    assert r_early.queries < r_bounded.queries
    assert r_early.rank_reached == p.n and r_bounded.rank_reached == p.n


def test_unknown_variant_rejected():
    p = MINI64
    rng = np.random.default_rng(75)
    pk, sk = pke.keygen(p, rng)
    from attack.oracle import DecapsOracle

    with pytest.raises(ValueError):
        pc_attack.recover_secret(pk, DecapsOracle(sk, p), p, variant="nope", rng=rng)


@pytest.mark.slow
@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
@pytest.mark.parametrize("variant", ["naive", "bounded", "early-stop"])
def test_recovery_all_presets(p, variant):
    res = _run_and_check(p, variant, seed=80 + p.n + hash(variant) % 7)
    assert res.rank_reached == p.n
