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
