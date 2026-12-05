# MiniAmoeba — a toy reproduction of the Amoeba (NGCC kem-02-1) FO-check bug

## Purpose

This repository is a university course assignment for *Applied Post-Quantum
Cryptography* (Profile A). It builds **MiniAmoeba**, a small, deliberately
simplified **toy model** of the vulnerable component of the Amoeba Ring-LWE
KEM (NGCC candidate kem-02) — it is **not** the real scheme, and none of its
parameters, sizes or hash choices are meant to be secure or standards-conforming.
The goals are: (1) reproduce bug **kem-02-1** — the FO re-encryption check in
decapsulation compares only every 4th ciphertext byte; (2) mount the published
**plaintext-checking key-recovery attack** that this bug enables, using only
the public key and a decapsulation oracle, and measure it statistically over
many keys; (3) **fix** the scheme (a constant-time full comparison,
`cmp_mode="full"`) and prove with tests and measurements that the bug and the
attack are gone while honest behaviour is unchanged. Everything is seeded and
reproducible; `DEV_LOG.md` is the full iteration log.

## The bug and the attack

### The bug (`mini_amoeba/kem.py`)

`Decaps` decrypts `ct`, ECC-decodes to `m'`, re-encrypts deterministically to
get `ct'`, and accepts iff `cmp_ct(ct, ct')` — this is the FO transform. The
comparison is the whole point of the exercise:

```python
def cmp_ct(a: bytes, b: bytes, p: Params) -> bool:
    if p.cmp_mode == CMP_FULL:
        # FIX: constant-time comparison of the entire ciphertext.
        return hmac.compare_digest(a, b)
    # BUG kem-02-1: stride-4 comparison -> only bytes 0,4,8,... are ever checked.
    return hmac.compare_digest(bytes(a[::4]), bytes(b[::4]))
```

Under `cmp_mode="every4"` (the bug) only one byte in four is ever checked, so
3/4 of the ciphertext — including, for every coefficient of `v` whose *both*
serialization bytes land on unchecked positions, that whole coefficient — can
be modified without changing acceptance. `attack/oracle.py` computes this set
generically from the layout (`blind_v_coeffs`), not by hardcoding indices.

### The attack (`attack/pc_attack.py`)

For an honest ciphertext the attacker built itself (so it knows `m`, `u`, `v`,
and the true codeword `w = encode(m)`), with `x = v - u·s`:

- **Pilot**: add `Q2` to a blind coordinate `v[p]` → a guaranteed single bit
  flip, which SECDED corrects. This pins exactly one error into the decoded
  word.
- **Probe** `i ≠ p`: add `Δ` to another blind coordinate `v[i]` (this shifts
  only `x_i`). The oracle **accepts ⟺ bit i did not flip** (one error →
  corrected → same `m` → re-encryption matches on the checked bytes; two
  errors → SECDED detects → implicit rejection). The response is a single
  monotone step as `Δ` increases.
- Binary-search the smallest flipping `Δ*`. From the decode rule
  `decode_bit(x) = round(2x/q) mod 2`, the flip boundary gives

  ```python
  _B_FLIP = {0: 833, 1: 2497}
  x_i = (b_const(int(probe.w[i])) - dstar) % p.q    # x_i = (B[w_i] - Delta*) mod q
  ```

- Each probe yields one linear equation over `Z_q`:

  ```python
  rows.append(Mu[i].astype(np.int64))
  rhs.append((int(probe.v[i]) - x_i) % p.q)   # (u*s)_i = (v_i - x_i) mod q, ORIGINAL v_i
  ```

  a row of the multiplication matrix `M(u)` (`ring.mul_matrix`). Collect
  equations from several honest ciphertexts until the system reaches rank `n`,
  solve mod `q` (`attack/linalg_modq.py`), center to `[-eta, eta]`.
- **Validation** (`validate_recovery`): the recovered `s` must give
  `e = b - a·s` with every coefficient in `[-eta, eta]`, and a key rebuilt
  from `s` must decapsulate 10 fresh honest ciphertexts to the same `K`.

Three variants (`recover_secret(..., variant=...)`):
- **naive** — search `Δ ∈ [0, q/2]` (the whole range);
- **bounded** — search a window `±W` around `q/4`,
  `W = ⌈10·√(2n)⌉` (`noise_window`), well above the measured noise;
- **early-stop** — the bounded search, but the rank of the collected system is
  checked after *every* probe (not just after each ciphertext), so it stops
  the instant rank `== n` instead of finishing the current ciphertext's full
  batch of probes.

Per-equation cost ≈ `log₂(window) + 2` (the two boundary probes that bracket
the step before the bisection starts); see `experiments/run_stats.theory_queries`.

## Toy model vs real Amoeba

The real-scheme column is sourced from the NGCC report
(<https://ngcc.dev/reports/kem-02.html>), Amoeba-576; where the report does
not state a value it is marked "not stated in report". The toy-model column
is read from this repo's code (file given in each row).

| Aspect | Real Amoeba-576 (report) | MiniAmoeba (this repo) |
|---|---|---|
| Ring / degree | `Z_q[X]/(X^576 − X^288 + 1)`, n = 576 | `Z_q[X]/(X^n − X^(n/2) + 1)` ≅ `Phi_6(X^(n/2))`, n ∈ {64, 96, 128} ([mini_amoeba/ring.py](mini_amoeba/ring.py)) |
| Modulus q | not stated in report | 3329, a fixed prime for all presets (Kyber's prime, chosen for convenience) ([mini_amoeba/params.py](mini_amoeba/params.py)) |
| Noise | "Gaussian and independent-bit approximation" (report's own analysis); exact distribution not stated | centered binomial `CBD_eta`, eta = 2, coefficients in [−2, 2] ([mini_amoeba/pke.py](mini_amoeba/pke.py)) |
| ECC | shortened extended Hamming, 1-correct/2-detect, fixed length `RLWE_ECC_N = 523` independent of n | shortened extended Hamming SECDED of length exactly `n`; `r` with `2^r ≥ n`, `k = n − r − 1` → `(n,k) = (64,57),(96,88),(128,120)` ([mini_amoeba/ecc.py](mini_amoeba/ecc.py)) |
| Hash / PRF | `G` = four **SM3-256** calls; final KDF is the contest's "pseudoXOF" | **SHA3-256** (H) / **SHAKE256** (G, KDF, `a`-expansion), documented substitution, `hashlib` ([mini_amoeba/hashing.py](mini_amoeba/hashing.py)) |
| Ciphertext / compression | `c1 ‖ compressed c2`; compression parameters not stated | `ser(u) ‖ ser(v)`, 2-byte little-endian uint16 per coefficient, **no compression** (`Params.d_v` exists but is an unimplemented stretch stub) ([mini_amoeba/serialize.py](mini_amoeba/serialize.py)) |
| Checked bytes (the bug) | "262 of 1,047" for Amoeba-576 (≈ 25.0%) | `n` of `4n` checked (every 4th byte of `ct_bytes = 4n`) — the same 1-in-4 structure, exactly `ct_bytes // 4` ([attack/oracle.py](attack/oracle.py), [mini_amoeba/kem.py](mini_amoeba/kem.py)) |
| Other FO bugs | several, e.g. **kem-02-6** (decode-failure oracle: `Decaps` returns early on an ECC failure, before re-encryption/implicit rejection) | only **kem-02-1** is modelled; a decode failure is folded into the *same* implicit-rejection branch as a comparison failure, so no separate status leaks — kem-02-6 is deliberately **not** reproduced ([mini_amoeba/kem.py](mini_amoeba/kem.py) `decaps`) |
| Parameter sets | 5 sets: 576 / 864 / 1152 / 1728 / 2304 | 3 arbitrary small sizes (64, 96, 128), chosen for fast, exhaustive testing — not scaled versions of the real sets |
| Constant-timeness | a full implementation concern | only structural: both branches of `cmp_mode` use `hmac.compare_digest`; this is **not** a real constant-time guarantee (the rest of the arithmetic is plain numpy) |
| Bug/fix toggle | fixed vs. patched are separate code trees | a single runtime switch, `Params.cmp_mode ∈ {"every4","full"}` / `Params.with_cmp(...)`, so both behaviours run from the same code for direct comparison |

## Repo layout

```
mini_amoeba/params.py       scheme parameters, presets (MINI64/96/128), cmp_mode
mini_amoeba/ring.py         R_q arithmetic (add/sub/mul, reduction, center)
mini_amoeba/ecc.py          shortened extended Hamming SECDED (encode/decode)
mini_amoeba/serialize.py    ring element / ciphertext (de)serialization
mini_amoeba/pke.py          KeyGen / Enc / Dec, CBD sampling, decode rule
mini_amoeba/kem.py          Encaps / Decaps, FO transform, cmp_ct (the bug/fix)
mini_amoeba/hashing.py      H / G / KDF (SHA3-256 / SHAKE256), domain separation
attack/oracle.py            DecapsOracle (hidden sk, query counter), blind-coord sets
attack/pc_attack.py         the plaintext-checking attack (pilot/probe/solve/validate)
attack/linalg_modq.py       rank / solve over Z_q
experiments/run_stats.py    statistics over many keys -> results/{per_key,summary}.csv
experiments/fix_report.py   explicit bonus (fix) numbers -> results/fix_{per_key,summary}.csv
experiments/plots.py        PNG plots from the CSVs
experiments/meta.py         shared results/metadata.json writer (seed, versions, git commit)
tests/test_*.py             unit, exhaustive, statistical and fix tests
demo.py                     step-by-step console demo (n=64, one key)
results/                    CSVs, PNGs and metadata.json (generated; see below)
DEV_LOG.md                  honest, append-only per-stage iteration log
```

## Setup (Linux)

Python 3.14.10 was used for all results below.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions installed for these results:

```
numpy==2.5.5
scipy==1.18.1
matplotlib==3.11.2
pytest==9.2.0
```

## Reproduction

```bash
pytest -m "not slow"                                                   # fast tests (~6 s; 129 tests)
pytest -m slow                                                        # slow statistical/exhaustive tests (~30 s; 18 tests)
python -m experiments.run_stats --n 64 96 128 --keys 100 --seed 1 --out results --overwrite  # -> results/{per_key,summary}.csv
python -m experiments.fix_report --keys 100 --seed 1 --out results --overwrite               # -> results/fix_{per_key,summary}.csv
python -m experiments.plots --dir results                             # -> results/*.png
python demo.py                                                        # console demo, n=64
```

The master seed used for the committed `results/` is **1** (verified: every
one of the 900 per-key seeds in `results/per_key.csv` re-derives exactly from
`np.random.default_rng(1).integers(0, 2**63-1, ...)` drawn in `(n, variant)`
order, and likewise for the 300 rows of `results/fix_per_key.csv`). Both
`run_stats` and `fix_report` now refuse to overwrite an existing results
directory unless `--overwrite` is given, and record their seed, key count,
command line, package versions and git commit into `results/metadata.json`.
A separate, deliberately small 3-key smoke run is kept at
`results/smoke_3keys/` (its own `metadata.json`, seed 1) for a quick sanity
check without waiting for the full 100-key run.

## Results

All numbers below come only from `results/summary.csv` and
`results/fix_summary.csv` (master seed 1, 100 keys per `(n, variant)`, every4
mode for the attack, generated 2026-12-03/2026-12-05). None are typed from
memory.

### Attack: success rate and query cost

| n | variant | success | 95% CP CI | queries mean ± std | eq. collected / used | queries/eq | theory (eq·(log₂w+2)) | fallbacks |
|---|---|---|---|---|---|---|---|---|
| 64 | naive | 100/100 | [0.9638, 1.0000] | 1187.85 ± 4.40 | 93 / 64 | 12.77 | 1181.1 | 0 |
| 64 | bounded | 100/100 | [0.9638, 1.0000] | 919.56 ± 2.83 | 93 / 64 | 9.89 | 914.5 | 0 |
| 64 | early-stop | 100/100 | [0.9638, 1.0000] | 632.36 ± 2.47 | 64 / 64 | 9.88 | 629.3 | 0 |
| 96 | naive | 100/100 | [0.9638, 1.0000] | 1800.06 ± 5.08 | 141 / 96 | 12.77 | 1790.8 | 0 |
| 96 | bounded | 100/100 | [0.9638, 1.0000] | 1432.39 ± 4.12 | 141 / 96 | 10.16 | 1426.8 | 0 |
| 96 | early-stop | 100/100 | [0.9638, 1.0000] | 975.21 ± 3.64 | 96 / 96 | 10.16 | 971.4 | 0 |
| 128 | naive | 100/100 | [0.9638, 1.0000] | 2413.84 ± 5.07 | 189 / 128 | 12.77 | 2400.4 | 0 |
| 128 | bounded | 100/100 | [0.9638, 1.0000] | 1963.73 ± 6.43 | 189 / 128 | 10.39 | 1950.8 | 0 |
| 128 | early-stop | 100/100 | [0.9638, 1.0000] | 1332.02 ± 4.77 | 128 / 128 | 10.41 | 1321.2 | 0 |

`queries/eq` = `q_mean / eq_collected_mean` from the CSV, i.e. the measured
per-equation cost; it matches the theory column to within 1% in every cell
(see `DEV_LOG.md`, "Post-review fixes" and the 2026-12-05 follow-up entry for
the accounting history). "eq collected" is every probe performed; "eq used" is
the rank reached (`== n` on success) — `early-stop` collects almost exactly the
minimum, `naive`/`bounded` collect a full ciphertext's worth (~1.5n) before
checking rank.

Plots (regenerated from these CSVs): [results/queries_histogram.png](results/queries_histogram.png)
(one panel per variant×n), [results/mean_queries_vs_n.png](results/mean_queries_vs_n.png),
[results/oracle_step.png](results/oracle_step.png) (the monotone accept/reject step
that the binary search exploits).

### Bonus (fix): `cmp_mode="full"`, 100 keys per n

| n | blind-mod accept rate, `full` | blind-mod accept rate, `every4` (bug, for contrast) | attack refused cleanly (0 queries) | honest `full` correct | honest K identical buggy vs. fixed |
|---|---|---|---|---|---|
| 64 | 0/3200 = 0.000 | 3200/3200 = 1.000 | 100/100 | 2000/2000 | 2000/2000 |
| 96 | 0/4800 = 0.000 | 4800/4800 = 1.000 | 100/100 | 2000/2000 | 2000/2000 |
| 128 | 0/6400 = 0.000 | 6400/6400 = 1.000 | 100/100 | 2000/2000 | 2000/2000 |

i.e. under the fix no blind-byte modification is ever accepted (vs. 100% under
the bug, for contrast), the attack raises `ValueError` and spends 0 oracle
queries on every one of the 300 keys, and honest `Encaps`/`Decaps` give
identical `K` whether `cmp_mode` is `every4` or `full` (20 honest
encapsulations × 100 keys × 3 presets = 2000 per row, all matching).

## Bonus fix: what changed and what proves it

The only change is `cmp_ct`'s branch for `cmp_mode == "full"`
(`mini_amoeba/kem.py`): instead of `a[::4]` vs `b[::4]`, it runs
`hmac.compare_digest(a, b)` over the entire ciphertext. Everything else in
`Encaps`/`Decaps` is identical code, driven by the same `Params` dataclass via
`with_cmp(CMP_FULL)` — so a bug/fix comparison is a one-field change, not a
different implementation.

Proof, by test:
- `tests/test_fix.py::test_blind_modifications_never_accepted_under_full` —
  exhaustive over the every4-blind coordinates, 5 keys per preset: a genuine
  no-flip blind modification is never accepted under `full`.
- `tests/test_fix.py::test_attack_fails_cleanly_under_full` — `blind_v_coeffs`
  is empty under `full`, so `recover_secret` raises `ValueError` before
  spending a single oracle query (`oracle.query_count == 0` asserted).
- `tests/test_fix.py::test_honest_K_identical_buggy_and_fixed` and
  `test_correctness_preserved_under_full_bulk` — honest `Encaps`/`Decaps`
  produce the same `K` under both modes, and ≥1000 honest round-trips agree.
- `experiments/fix_report.py`, run over 100 keys per preset (see table above),
  reproduces the same conclusions as population statistics rather than a
  handful of keys, with a CSV + `metadata.json` record of the seed used.

## Assumptions

- `2^r ≥ n` (not the brief's prose `2^r > n`) — the standard shortened
  extended-Hamming rule, and the only one consistent with `k = 57/88/120`
  (see `DEV_LOG.md`, stage 1).
- Deserialization **rejects** any coefficient `≥ q` (non-canonical ciphertexts
  are implicitly rejected), so the attack never relies on undefined decoder
  behaviour (`mini_amoeba/serialize.py`).
- The attacker gets **only** `pk` and a `DecapsOracle`; the secret key is
  name-mangled inside the oracle and never passed to attack code (enforced by
  `tests/test_attack.py::test_attack_api_takes_no_secret_key`).

## AI usage

The code, tests and experiment scripts in this repository were written with
Claude Code. `DEV_LOG.md` is the honest, append-only iteration log: what was
generated at each stage, which tests failed and why, and how issues were
fixed — including the one real specification defect found (`2^r > n` vs.
`2^r ≥ n`) and the accounting bug in the theoretical query-cost formula found
in a later review pass. The author verified the attack's mathematics
(the pilot/probe derivation, the decode-boundary constants, the linear system
over `Z_q`) by hand before and independent of the implementation.

## References

- NGCC report on kem-02: <https://ngcc.dev/reports/kem-02.html>
- ePrint 2026/2266
- The Amoeba KEM specification
