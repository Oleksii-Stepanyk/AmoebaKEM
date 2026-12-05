"""Attack side: a decapsulation oracle, the plaintext-checking key-recovery
attack against the kem-02-1 bug, and a mod-q linear solver.

Hard rule enforced throughout: the attack code is given only the public key and
an oracle object.  It never receives, and cannot read, the secret key.
"""
