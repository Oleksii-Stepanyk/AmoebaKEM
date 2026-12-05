"""Stage-1 tests for the parameter dataclass and its derived quantities."""

import pytest

from mini_amoeba.params import (
    CMP_EVERY4,
    CMP_FULL,
    MINI64,
    MINI96,
    MINI128,
    PRESETS,
    Params,
    preset,
)


def test_ecc_dimensions_match_brief():
    # The brief pins these exact (n, k) pairs; they force the 2^r >= n rule.
    assert (MINI64.n, MINI64.k) == (64, 57)
    assert (MINI96.n, MINI96.k) == (96, 88)
    assert (MINI128.n, MINI128.k) == (128, 120)


def test_r_is_smallest_with_2r_ge_n():
    for p in PRESETS.values():
        assert (1 << p.r) >= p.n
        assert (1 << (p.r - 1)) < p.n  # minimality
        assert p.k == p.n - p.r - 1


def test_q_scaling_constants():
    # q = 3329: Q2 = round(q/2) half-up = 1665; q4 = round(q/4) = 832.
    for p in PRESETS.values():
        assert p.q == 3329
        assert p.q2 == 1665
        assert p.q4 == 832


def test_serialization_sizes():
    for p in PRESETS.values():
        assert p.coeff_bytes == 2
        assert p.poly_bytes == 2 * p.n
        assert p.ct_bytes == 4 * p.n


def test_with_cmp_flips_mode_only():
    buggy = MINI64
    fixed = buggy.with_cmp(CMP_FULL)
    assert buggy.cmp_mode == CMP_EVERY4
    assert fixed.cmp_mode == CMP_FULL
    # Everything else identical.
    assert (fixed.name, fixed.n, fixed.q, fixed.eta) == (
        buggy.name,
        buggy.n,
        buggy.q,
        buggy.eta,
    )


def test_preset_lookup_and_override():
    assert preset(96) is MINI96
    assert preset(128, CMP_FULL).cmp_mode == CMP_FULL
    with pytest.raises(KeyError):
        preset(100)


def test_invalid_params_rejected():
    with pytest.raises(ValueError):
        Params(name="bad", n=64, cmp_mode="half")
    with pytest.raises(ValueError):
        Params(name="bad", n=63)  # odd n
