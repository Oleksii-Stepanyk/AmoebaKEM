"""Stage-1 tests for the hashing layer: determinism, output lengths, and that
domain separation actually separates domains."""

import pytest

from mini_amoeba import hashing as h


def test_lengths():
    assert len(h.H(b"pk")) == h.H_BYTES == 32
    assert len(h.G(b"m" + h.H(b"pk"), 100)) == 100
    assert len(h.KDF(h.KDF_ACC, b"m", b"hct")) == h.KEY_BYTES == 32
    assert len(h.expand_a_bytes(b"seed", 256)) == 256


def test_determinism():
    assert h.H(b"abc") == h.H(b"abc")
    assert h.G(b"abc", 64) == h.G(b"abc", 64)
    assert h.KDF(h.KDF_ACC, b"abc") == h.KDF(h.KDF_ACC, b"abc")


def test_domain_separation():
    # Same input bytes must not collide across primitives (different DS tags).
    msg = b"collision?"
    assert h.H(msg) != h.G(msg, 32)
    assert h.H(msg) != h.KDF(h.KDF_ACC, msg)
    assert h.G(msg, 32) != h.expand_a_bytes(msg, 32)
    # acc vs rej must differ even on identical trailing bytes.
    assert h.KDF(h.KDF_ACC, msg) != h.KDF(h.KDF_REJ, msg)


def test_kdf_rejects_bad_label():
    with pytest.raises(ValueError):
        h.KDF(b"nope", b"x")
