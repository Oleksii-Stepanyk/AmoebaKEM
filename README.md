# MiniAmoeba — a toy reproduction of the Amoeba (NGCC kem-02-1) FO-check bug

A small, faithful **model** of the vulnerable component of the Amoeba Ring-LWE
KEM (NGCC candidate kem-02), built to:

1. reproduce bug **kem-02-1** — the ciphertext comparison in decapsulation
   advances its index by 4, so only every 4th byte is checked;
2. mount the published **plaintext-checking key-recovery attack** that this bug
   enables, using only the public key and a decapsulation oracle;
3. **fix** the scheme (constant-time full comparison) and prove the fix with
   tests.

Everything is seeded and reproducible. This is a **teaching toy**: small
parameters, no performance or side-channel hardening beyond the structural
`compare_digest` used to make the bug/fix contrast meaningful.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest -m "not slow"                                   # fast unit tests (~2 s)
pytest -m slow                                         # heavy statistical/exhaustive tests
python -m experiments.run_stats --n 64 96 128 --keys 100 --seed 1   # stats -> results/*.csv
python -m experiments.plots                            # plots -> results/*.png
python -m experiments.fix_report --keys 10 --seed 1    # explicit bonus (fix) numbers
python demo.py                                         # step-by-step console demo (n=64)
```

## The scheme (MiniAmoeba)

- **Ring** `R_q = Z_q[X]/(X^n - X^(n/2) + 1)`, `q = 3329` (prime), `eta = 2`
  (centered binomial `CBD_2`). Presets `n ∈ {64, 96, 128}`.
  The modulus is `Phi_6(X^(n/2))`, so `X^(3n/2) = -1` and `X^(3n) = 1`.
- **ECC**: shortened extended Hamming SECDED of length `n` (corrects 1 error,
  detects 2). `r` Hamming parity bits with `2^r ≥ n`, plus 1 overall parity bit,
  `k = n - r - 1` data bits → `(n,k) = (64,57), (96,88), (128,120)`.
- **Encode/Decode poles**: bit 1 is placed at `Q2 = round(q/2) = 1665`; the
  decode rule is `decode_bit(x) = round(2x/q) mod 2`, i.e. `bit 1 ⟺ 833 ≤ x ≤ 2496`.
- **KEM (FO transform)**: `Encaps` derives coins from `G(m‖H(pk))`;
  `Decaps` decrypts, ECC-decodes, re-encrypts and **compares**. `cmp_mode`:
  - `every4` (**BUG**): compares only bytes `i % 4 == 0`;
  - `full` (**FIX**): `hmac.compare_digest` over the whole ciphertext.
  A decode failure folds into implicit rejection (we isolate kem-02-1 and do
  **not** reproduce kem-02-6).

## The attack (math)

For an honest ciphertext the attacker built (it knows `m`, `u`, `v`,
`w = encode(m)`), with `x = v - u·s`:

- **Pilot**: add `Q2` to a blind `v[p]` → one guaranteed bit flip, SECDED
  corrects it. This pins exactly one error.
- **Probe** `i ≠ p`: add `Δ` to blind `v[i]` (shifts only `x_i`). The oracle
  **accepts ⟺ bit i did not flip** (1 error → corrected → same `m`; 2 errors →
  detected → reject). The response is a single monotone step in `Δ`.
- Binary-search the smallest flipping `Δ*`; from the decode rule,
  `x_i = (B[w_i] - Δ*) mod q` with `B[0]=833, B[1]=2497`.
- Each probe gives one equation `(u·s)_i = (v_i - x_i) mod q`, a row of the
  multiplication matrix `M(u)`. Collect to rank `n`, solve mod `q`, center to
  `[-eta, eta]`.

Three variants:
- **naive** — search `Δ ∈ [0, q/2]` (~13 queries/equation: log₂(q/2) + 2 boundary probes);
- **bounded** — search a window `±W` around `q/4`, `W = ⌈10·√(2n)⌉` (~10σ above
  the measured max noise 68/82/96), ~10 queries/equation;
- **early-stop** — bounded search, but stop the instant the collected system
  reaches rank `n` (checked after every probe), so it collects the *minimum* `n`
  equations instead of the ~1.5n that naive/bounded gather per full ciphertext.

Per-equation cost ≈ `log₂(window) + 2` (the `+2` is the two boundary probes that
bracket the step). The `experiments/run_stats` output reports `eq(collected/used)`
where *used* = rank = `n`.

## Differences from the real scheme (toy vs real)

| Aspect | Real Amoeba-576 | MiniAmoeba (this repo) |
|---|---|---|
| Ring degree | n = 576 | n ∈ {64, 96, 128} |
| Modulus q | scheme-specific | 3329 (Kyber's prime, convenient) |
| Hash/PRF | **SM3** | **SHA3-256 / SHAKE256** (documented substitution) |
| Ciphertext | c1 ‖ compressed c2 | ser(u) ‖ ser(v), uint16-LE, **no compression** (`d_v` is a stretch stub) |
| Checked bytes | 262 / 1047 | n / 4n (same every-4th-byte structure) |
| Other FO bugs | several (e.g. kem-02-6) | only **kem-02-1** modelled |
| Constant-timeness | full implementation concern | only structural (`compare_digest`), not a real CT guarantee |

## Assumptions

- `2^r ≥ n` (not the brief's prose `2^r > n`) — this is the standard shortened
  extended-Hamming rule and the only one consistent with `k = 57/88/120`
  (see `DEV_LOG.md`, stage 1).
- Deserialization **rejects** any coefficient `≥ q` (non-canonical ciphertexts
  are implicitly rejected), so the attack never relies on undefined decoder
  behaviour.
- The attacker gets **only** `pk` and a `DecapsOracle`; the secret key is
  name-mangled inside the oracle and never passed to attack code (enforced by a
  test on the function signatures).

## Layout

```
mini_amoeba/   params ring ecc serialize pke kem hashing   # the scheme
attack/        oracle pc_attack linalg_modq                # oracle + attack + mod-q solver
experiments/   run_stats plots                             # statistics and figures
tests/         test_*.py                                   # unit + statistical + fix tests
demo.py        console demo (n=64, one key)
results/       CSVs + PNGs (generated)
DEV_LOG.md     honest per-stage iteration log
```
