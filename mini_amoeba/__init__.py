"""MiniAmoeba: a small, faithful model of the vulnerable component of the
Amoeba (NGCC kem-02) Ring-LWE KEM, built to reproduce the kem-02-1 FO-check
bug (comparison skips 3 of every 4 ciphertext bytes) and a plaintext-checking
key-recovery attack against it, then to fix it.

This is a TOY model with small parameters; see README.md for the exact list of
differences from the real scheme.
"""
