"""Stage-4 tests for the PKE: decode rule, correctness, and noise margin."""

import numpy as np
import pytest

from mini_amoeba import pke, ring
from mini_amoeba.ecc import STATUS_OK
from mini_amoeba.params import MINI64, MINI96, MINI128

PRESETS = [MINI64, MINI96, MINI128]


def _fresh_coins(rng, p):
    return rng.bytes(pke.coins_len(p))


# ---- pin #3b: exhaustive decode-rule test over all x in [0, q) -------------

@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_decode_rule_exhaustive(p):
    """For EVERY x in [0, q), the integer decode rule equals the documented
    band 'bit 1 <=> 833 <= x <= 2496'."""
    for x in range(p.q):
        expected = 1 if (833 <= x <= 2496) else 0
        assert pke.decode_bit(x, p) == expected, f"x={x}"
    # vector form must agree with scalar form
    xs = np.arange(p.q, dtype=np.int64)
    vec = pke.decode_bits(xs, p)
    scal = np.array([pke.decode_bit(int(x), p) for x in xs], dtype=np.uint8)
    assert np.array_equal(vec, scal)


@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_correctness_quick(p):
    """Fast correctness check (non-slow): a few hundred roundtrips per preset."""
    rng = np.random.default_rng(30)
    pk, sk = pke.keygen(p, rng)
    for _ in range(300):
        m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
        coins = _fresh_coins(rng, p)
        u, v = pke.enc(pk, m, coins, p)
        mprime, status = pke.dec(sk, u, v, p)
        assert status == STATUS_OK
        assert np.array_equal(mprime, m)


@pytest.mark.slow
@pytest.mark.parametrize("p", PRESETS, ids=lambda p: p.name)
def test_correctness_and_noise_margin(p):
    """>= 10000 roundtrips per preset; also report max |noise| vs q/4.

    The noise delta_i = center(x_i - Q2*w_i) must stay strictly below q/4 = 832
    for decoding to be correct; we assert that and print the observed maximum.
    """
    rng = np.random.default_rng(31)
    N = 10000
    max_noise = 0
    for _ in range(N):
        # a fresh key occasionally, to vary s/e as well
        pk, sk = pke.keygen(p, rng)
        m = rng.integers(0, 2, size=p.k, dtype=np.uint8)
        coins = _fresh_coins(rng, p)
        u, v = pke.enc(pk, m, coins, p)
        mprime, status = pke.dec(sk, u, v, p)
        assert status == STATUS_OK and np.array_equal(mprime, m)

        # measure noise against the true codeword
        w = pke.get_code(p).encode(m).astype(np.int64)
        x = pke.decrypt_x(sk, u, v, p)
        delta = ring.center((x - p.q2 * w) % p.q, p)
        max_noise = max(max_noise, int(np.abs(delta).max()))
    print(f"\n[{p.name}] max|noise| over {N} = {max_noise}  (q/4 = {p.q4})")
    assert max_noise < p.q4
