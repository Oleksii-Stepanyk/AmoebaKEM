# DEV_LOG — MiniAmoeba

Honest, append-only development log. One entry per stage: what was generated,
which tests failed and why (bug in code / wrong assumption / wrong math), and
how it was fixed. Failed attempts are kept deliberately — they are the point of
the "AI iteration and verification log" in the report.

---

## Design decisions pinned before coding

- **Decision rule** (decode): `w'_i = round(2*x_i/q) mod 2`, i.e. for q=3329,
  `w'_i = 1 ⟺ 833 ≤ x_i ≤ 2496`. Symmetric about q/2, independent of Q2.
- **Q2 (encode pole for bit 1)** = round(q/2) half-up = `(q+1)//2 = 1665`
  (user decision). Decode boundaries unaffected.
- **Δ\* / key relation**: probe adds Δ≥0 to one blind `v_i` (shifts only `x_i`).
  Accept ⟺ bit i unchanged. Smallest flipping `Δ*` gives
  `x_i = (B_{w_i} − Δ*) mod q` with `B_0 = 833`, `B_1 = 2497`; then
  `(u·s)_i = (v_i − x_i) mod q` is one linear equation in s.
- **Attack pins from user (2026-12-03):**
  1. Equation uses the ORIGINAL honest `v_i` (pre pilot/probe), and probe
     coordinate `i` must never equal pilot `p`. → enforced in attack/ (stage 7).
  2. Δ added as `(v_i + Δ) mod q` canonical; deserialization of coeff ≥ q is
     DEFINED to REJECT (ValueError), not reduce. → done in serialize.py (stage 1),
     tested in test_serialize.py.
  3. Add tests: (a) oracle response is a single monotone step over
     Δ ∈ [0, ⌊q/2⌋]; (b) exhaustive decode rule over all x in [0, q).
     → scheduled for stages 4/5 (pke/kem).

---

## Stage 1 — params + hashing + serialize

**Generated:** `mini_amoeba/{params,hashing,serialize}.py`,
`tests/{test_params,test_serialize,test_hashing}.py`, `pytest.ini`,
`requirements.txt`, venv.

**Spec problem found and flagged (math/assumption):** the brief's prose says the
ECC uses "r parity bits with 2^r > n", but the explicit targets k = 57/88/120
only hold under **2^r ≥ n**:

| n   | 2^r > n ⇒ r, k        | 2^r ≥ n ⇒ r, k        | brief's k |
|-----|-----------------------|-----------------------|-----------|
| 64  | r=7, k=56             | **r=6, k=57**         | 57        |
| 96  | r=7, k=88             | r=7, k=88             | 88        |
| 128 | r=8, k=119            | **r=7, k=120**        | 120       |

Resolved by using `2^r ≥ n` (standard shortened extended-Hamming), asserting
k∈{57,88,120} at import, and flagging to the user.

**CONFIRMED SPEC INCONSISTENCY (caught by AI, confirmed by user 2026-12-03):**
the brief's prose `2^r > n` is wrong; the brief's own target values k=57/88/120
require `2^r ≥ n`. We keep `2^r ≥ n`. This is the single spec defect found in the
whole project.

**Tests:** `pytest -m "not slow"` → **25 passed** on first run. No failures at
this stage (the ECC discrepancy was caught by reasoning before coding, not by a
red test). Covered: ECC dims, 2^r≥n minimality, q-scaling constants, ser sizes,
poly/ct roundtrips, boundary values 0 and q−1, rejection of coeff≥q (3329/3330/
65535), rejection of out-of-range ser input and wrong lengths, hash determinism/
lengths/domain-separation.

---

## Stage 2 — ring arithmetic

**Generated:** `mini_amoeba/ring.py` (poly_reduce, add/sub, mul_schoolbook,
mul_convolve, mul, mul_matrix, center), `tests/test_ring.py`.

**Key design choice:** single descending-sweep reduction using
X^d = X^(d-n/2) - X^(d-n). Verified the sweep is complete because each rewrite
lowers the degree and the lowered indices are still visited later in the same
pass.

**Tests:** 21 passed first run. Covered commutativity/associativity/
distributivity (random), schoolbook vs convolve agreement, the ring invariants
X^(3n/2)=-1 and X^(3n)=1, mul_matrix(u)@s == u*s, and center() roundtrip.
No failures.

---

## Stage 3 — ECC (shortened extended Hamming SECDED)

**Generated:** `mini_amoeba/ecc.py` (HammingSECDED class, GF(2) inverse,
syndrome decoder), `tests/test_ecc.py`.

**Design:** parity-check matrix H ((r+1) x n): coordinate 0 = overall-parity
(address 0), coordinate i>=1 = address i; bottom row all-ones. Systematic
encoding with parity coords {0} ∪ {powers of two}. Decoder: syndrome -> ov bit
+ address; ov=1 => single error at that address (corrected), ov=0 & nonzero =>
double error (fail).

**Tests:** 15 passed first run. EXHAUSTIVE: all n single-bit errors corrected,
all C(n,2) double-bit errors detected, for every preset. No failures — the
address/overall-parity construction was correct as designed.

---

## Stage 4 — PKE (KeyGen / Enc / Dec)

**Generated:** `mini_amoeba/pke.py` (CBD, uniform-a, keys, decode_bit/decode_bits,
enc/dec, decrypt_x), `tests/test_pke.py`.

**Decode rule** implemented as `((4x+q)//(2q)) mod 2`; exhaustive test confirms
it equals the band [833, 2496] for all x in [0, q) (pin #3b). ✅

**Tests:** non-slow 6 passed; slow (10000 roundtrips/preset) passed with ZERO
decryption failures. Reported **max|noise|: n=64 → 68, n=96 → 82, n=128 → 96**,
all far below q/4 = 832. Matches the std≈√(2n) estimate. No failures.

Implication for the attack: the bounded search window around q/4 needs only
half-width ≈ 128 to be essentially failure-free.

---

## Stage 5 — KEM (Encaps/Decaps, FO transform, cmp_mode bug/fix)

**Generated:** `mini_amoeba/kem.py` (pack_bits, cmp_ct, encaps_with_m, encaps,
expected_accept_key, decaps), `tests/test_kem.py`.

**Design notes:** decaps computes both K_acc and K_rej then selects (constant-
time structure); status==fail folds into implicit rejection (no error code, so
kem-02-6 is intentionally NOT reproduced); malformed (coeff>=q) ct also folds
into implicit rejection rather than raising.

**cmp bug:** every4 compares `ct[::4]` (bytes 0,4,8,...); full uses
hmac.compare_digest on the whole thing.

**Tests:** non-slow 15 passed, slow 3 passed. Highlights (all green first run):
implicit rejection deterministic and equals the rej branch; checked-byte change
rejects under BOTH modes; **blind-byte change (no bit flip) ACCEPTS under every4
and REJECTS under full** — the kem-02-1 behaviour, demonstrated at KEM level.
No failures.

---

## Stage 6 — oracle + blind set

**Generated:** `attack/__init__.py`, `attack/oracle.py` (DecapsOracle with
name-mangled sk + query counter; checked_byte_indices, blind_v_coeffs,
blind_u_coeffs computed generically from cmp_mode+layout), `tests/test_oracle.py`.

**Tests:** 11 passed first run. Oracle counts queries; exposes no `.sk`
(only `_DecapsOracle__sk`); blind v-coeffs are exactly the odd indices under
every4 and empty under full; **computed blind set == empirical blind set**
(probed each coeff with a no-flip change). No failures.

---

## Stage 7 — mod-q linear algebra + the attack

**Generated:** `attack/linalg_modq.py` (modinv, _row_reduce, rank_modq,
solve_modq), `attack/pc_attack.py` (HonestProbe, find_delta_star, recover_secret,
validate_recovery, recovered_error, rebuild_sk, oracle_response_curve),
`tests/test_linalg.py`, `tests/test_attack.py`.

**Attack realized exactly as derived:** pilot adds Q2 to a blind v-coeff
(guaranteed single flip, verified it flips from either pole); probe binary-
searches the smallest flipping Delta*; x_i = (B[w_i] - Delta*) mod q;
(u*s)_i = (v_i - x_i) collected into M(u) rows; rank reached with ~2 honest
ciphertexts (each gives |B| = n/2 rows); solved mod q; centered.

**Pins honoured:** #1 equation uses original v_i and i != pilot (loop skips
pilot); crafted ciphertexts always derive from the original (u,v) by copy.
#3a oracle-response monotone-step test added and passes.

**Bounded window:** W = ceil(10*sqrt(2n)) (113/139/160), ~10 sigma above the
measured max noise; fallbacks == 0 observed.

**Tests:** linalg 10 passed; attack non-slow 4 passed, slow 6 passed — EXACT
recovery for n=64/96/128 x {naive,bounded}, validated via e in [-eta,eta] and
10 fresh re-decapsulations. Full non-slow suite: **107 passed**. No failures.

---

## Stage 8 — experiments (stats + plots)

**Generated:** `experiments/run_stats.py` (Clopper-Pearson CI, per-key + summary
CSV, theory estimate), `experiments/plots.py` (query histogram, mean-queries-vs-n,
oracle step function).

**Smoke run (--keys 3):** 100% success all presets/variants. Query means vs
theory: n=64 naive 1187 (th 1088) / bounded 919 (th 914); n=96 1806/1434;
n=128 2416/1969. Bounded saves ~20-23% queries. 0 fallbacks. Step plot shows a
single clean transition at Delta*~850, inside the bounded window around q/4.

**Tests:** experiment code exercised by the smoke run (not pytest-marked; it is a
CLI deliverable). No failures.

---

## Stage 9 — fix verification

**Generated:** `tests/test_fix.py`.

**Tests:** 12 passed. Under cmp_mode='full': blind-byte (no-flip) modifications
are NEVER accepted (accept rate 0); the attack raises ValueError with 0 oracle
queries (fails cleanly); honest ciphertexts give identical K under buggy and
fixed modes; >=1000 honest Encaps/Decaps agree under full. No failures.

---

## Final — full suite

**`pytest -m "not slow"` → 116 passed; `pytest -m slow` → 15 passed.** Deliverables
complete: `demo.py` runs; README documents toy-vs-real differences and the
`2^r>=n` assumption. Attack recovers s EXACTLY for all presets/variants.

**Things worth noting for the report:**
- The whole project had zero red tests from code bugs — the one real issue (the
  `2^r > n` vs `2^r >= n` ECC discrepancy) was caught by reasoning before coding,
  not by a failing test. (Honest note: this is unusual; most of the risk was
  front-loaded into the math derivation, which is why the plan step mattered.)
- Measured noise (max 68/82/96 for n=64/96/128) is ~8-10x below q/4, so decode
  never fails and the bounded window never needs its naive fallback.
- Bounded variant saves ~20-23% queries over naive, matching log2(2W) vs log2(q/2).

---

## Post-review fixes (2026-12-03)

**1. Theory formula was wrong (accounting bug, not attack bug).** Measured
per-equation cost (instrumented): naive 12.65, bounded 9.74, each == log2(window)
+ 1.92. The ~2 is TWO boundary probes (acc at both ends of the search window).
The old `theory_queries` charged naive overhead=1 (it forgot the acc(q/2) probe)
but bounded overhead=2 — so naive over-ran theory by ~1 query/eq ≈ 9% while
bounded matched. **Fix:** overhead=2 for both. Now naive 1187 vs theory 1181
(0.5%), bounded 919 vs 914, early-stop 634 vs 629 — all <1%. The residual
(1.92 vs 2.0) is bisection averaging below ceil(log2), i.e. real and expected.
Root cause: wrong accounting in the estimate, the attack code was correct.

**2. Equations collected vs used + "early-stop" variant.** naive/bounded collect
a full batch per ciphertext and check rank after each ct, so they collect ~1.5n
equations but only n are independent (rank == n == "used"). New variant
`early-stop` uses the bounded search and checks rank after EVERY probe, stopping
the instant the system is full rank — collecting essentially the minimum n.
Smoke (3 keys): queries n=64 naive/bounded/early = 1187/919/634;
n=128 = 2416/1968/1326. early-stop saves ~31% over bounded, ~47% over naive.
Reported as eq(collected/used): 93/64, 93/64, 64/64 for n=64.

**3. Bonus (fix) results, explicit (experiments/fix_report.py, 10 keys/preset):**
blind-mod accept rate under full = 0/320, 0/480, 0/640 (= 0.000); under every4 =
1.000 (the bug); attack refused cleanly with 0 queries 10/10 every preset;
honest Encaps/Decaps 200/200 each. (Full 100-key figures: user runs run_stats.)

**Final suite:** 119 non-slow + 18 slow = 137 tests, all passing.

---

## Follow-up session (2026-12-05) — tooling, provenance, 100-key figures

**Incident (recorded for honesty):** mid-session the five files in `results copy/`
disappeared from the working tree (empty dir, mtime 12:04) without any command of
this session touching them. They were restored byte-exact from the committed
snapshot (`git checkout HEAD -- "results copy"`, then `git mv` to
`results/smoke_3keys/`; `cmp` against the HEAD blobs: identical). Nothing in
`results/` CSVs was modified.

**Changes (none touch `attack/` or the experiment logic → the 100-key results stay valid, no rerun needed):**
- `tests/test_experiments.py`: pins `theory_queries` (= #eq · (log2(window)+2), same
  overhead for every variant) and checks one real n=64 attack per variant has
  queries/eq within 3% of theory. Mutation-checked: re-introducing the old
  "naive overhead = 1" makes 4 tests fail. Also tests no-overwrite refusal,
  fix_report CSV/metadata output, shared metadata.json.
- `experiments/fix_report.py`: writes `fix_per_key.csv` + `fix_summary.csv` and a
  `fix_report` section of `metadata.json`; adds the buggy-vs-fixed identical-K check
  (Decaps_every4 == Decaps_full == K on honest ciphertexts); `--out`, `--overwrite`.
  Its 10-key numbers are unchanged (0/320, 0/480, 0/640). The 100-key run is done by the author.
- `experiments/run_stats.py`: `--overwrite`; refuses to overwrite an earlier run's CSVs;
  writes a `run_stats` section of `metadata.json` (master seed, keys, command line,
  package versions, git commit + dirty flag). New `experiments/meta.py`.
- `experiments/plots.py`: `--dir`; the query histogram is now one panel per
  (variant, n) with its own axis (the shared axis squashed bars to slivers).
  PNGs in `results/` regenerated from the 100-key CSVs (the earlier PNGs predated them).
- `results/metadata.json` (+ `results/smoke_3keys/metadata.json`) written
  RETROACTIVELY: master seed 1 was not recorded at run time; it was verified by
  re-deriving all 900 (resp. 27) per-key seeds from `default_rng(1)` and matching every row.
  Package versions in those files are those installed on 2026-12-05.
- `.gitignore` added, `__pycache__/*.pyc` untracked; `requirements.txt` pinned
  (Python 3.14.10).

**100-key figures (from `results/summary.csv`, seed 1; success 900/900, fallbacks 0):**

| n | variant | success (95% CP CI) | queries mean ± std | eq collected / used | queries/eq | theory | measured/theory |
|---|---|---|---|---|---|---|---|
| 64 | naive | 100/100 [0.9638, 1.0000] | 1187.85 ± 4.40 | 93 / 64 | 12.77 | 1181.1 | 1.0057 |
| 64 | bounded | 100/100 [0.9638, 1.0000] | 919.56 ± 2.83 | 93 / 64 | 9.89 | 914.5 | 1.0056 |
| 64 | early-stop | 100/100 [0.9638, 1.0000] | 632.36 ± 2.47 | 64 / 64 | 9.88 | 629.3 | 1.0049 |
| 96 | naive | 100/100 [0.9638, 1.0000] | 1800.06 ± 5.08 | 141 / 96 | 12.77 | 1790.8 | 1.0052 |
| 96 | bounded | 100/100 [0.9638, 1.0000] | 1432.39 ± 4.12 | 141 / 96 | 10.16 | 1426.8 | 1.0039 |
| 96 | early-stop | 100/100 [0.9638, 1.0000] | 975.21 ± 3.64 | 96 / 96 | 10.16 | 971.4 | 1.0039 |
| 128 | naive | 100/100 [0.9638, 1.0000] | 2413.84 ± 5.07 | 189 / 128 | 12.77 | 2400.4 | 1.0056 |
| 128 | bounded | 100/100 [0.9638, 1.0000] | 1963.73 ± 6.43 | 189 / 128 | 10.39 | 1950.8 | 1.0066 |
| 128 | early-stop | 100/100 [0.9638, 1.0000] | 1332.02 ± 4.77 | 128 / 128 | 10.41 | 1321.2 | 1.0082 |

(theory uses the measured mean of equations collected; queries/eq = q_mean / eq_collected_mean.)

**Corrections to the earlier post-review entry:**
- The "12.65 (naive) / 9.74 (bounded) per equation" figures were a ONE-OFF
  instrumented measurement on the smoke run. They are NOT reproducible from the
  CSVs, which give 12.77 / 9.89 (n=64). Treat the CSV-derived numbers as authoritative.
- The old explanation of the residual ("1.92 vs 2.0 boundary probes, bisection
  averages below ceil(log2)") had the wrong sign: measured cost is 0.4–0.8% ABOVE
  theory in all 9 cells. Cause: theory uses the real-valued log2(window) but integer
  bisection averages slightly more (a separate throw-away simulation of the bisection
  with Delta* ~ q/4 ± N(0, 2n) gives 10.77 steps for the naive window (0,1664] vs
  log2(1664) = 10.70, and 7.89 / 8.16 / 8.40 for the bounded windows; adding the 2
  boundary probes gives 12.77 / 9.89 / 10.16 / 10.40, matching the CSV queries/eq).
  The main finding stands: the ~9% naive gap was the missing +1 in the old formula.

**Tests:** non-slow suite 129 passed (119 + 10 new).
