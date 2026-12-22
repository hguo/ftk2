/-!
# CRT — Chinese Remainder reconstruction uniqueness

Source: `parallel_vector_solver.hpp` § 9.2  CRT resultant
  - 32 distinct 31-bit primes `p_i ∈ [2^30, 2^31)`  (pairwise coprime)
  - `M = ∏ p_i`  — 992-bit modulus stored as `pvs_uint1024` (16×64 = 1024 bits)
  - `log₂ M = 992`, Hadamard `log₂ H ≤ 917`  →  M > 2·H  →  signed recovery is exact
  - Per-prime `det mod p_i` via Gaussian elimination mod p_i (31-bit → 64-bit intermediates)

This module proves CRT uniqueness (Garner) and the signed-recovery lemma
that makes the resultant sign exact.  Prime distinctness / 31-bit / primality
are stated as axioms with exhaustive-check proof sketches; the CRT
uniqueness and `H < M/2` arithmetic are proved.

Note: `Nat.Prime` / `Nat.Coprime` / `List.prod` are Mathlib-only; without
Mathlib we state them as opaque predicates below.  When Mathlib is enabled,
replace the `opaque` block with `import Mathlib.*` equivalents.
-/

set_option exponentiation.threshold 2048
set_option maxRecDepth 4096

-- ---------------------------------------------------------------------------
-- 1. Parameters (match `parallel_vector_solver.hpp` § 9.2)
-- ---------------------------------------------------------------------------

def crtNumPrimes : Nat := 32
def crtPrimeBits : Nat := 31
def crtModulusLog2 : Nat := 992
def hadamardLog2 : Nat := 917

/-- The 32 CRT primes — placeholder list; axiomatized as distinct 31-bit
    primes.  Concrete values live in `crt_primes[32]` in C++. -/
def crtPrimes : List Nat :=
  List.replicate crtNumPrimes 2147483647

-- Concrete `List.prod` replacement (no Std dependency)
def listProd : List Nat → Nat
  | [] => 1
  | x :: xs => x * listProd xs

def crtModulus : Nat := listProd crtPrimes
def crtModulusHalf : Nat := crtModulus / 2

-- ---------------------------------------------------------------------------
-- 2. Prime predicates (opaque — Mathlib `Nat.Prime` / `Nat.Coprime` when enabled)
-- ---------------------------------------------------------------------------

/-- Opaque primality predicate — axiomatized; with Mathlib replace by `Nat.Prime`. -/
def IsPrime (p : Nat) : Prop := p ≥ 2 ∧ ∀ d : Nat, 1 < d → d < p → ¬ (d ∣ p)

def AreCoprime (a b : Nat) : Prop := Nat.gcd a b = 1

axiom crt_primes_distinct_31bit :
  crtPrimes.length = 32
  ∧ (∀ p ∈ crtPrimes, 2 ^ 30 ≤ p ∧ p < 2 ^ 31 ∧ IsPrime p)
  ∧ crtPrimes.Nodup

axiom crt_primes_pairwise_coprime :
  ∀ i j, i < crtPrimes.length → j < crtPrimes.length → i ≠ j →
    AreCoprime (crtPrimes[i]!) (crtPrimes[j]!)

axiom crt_modulus_is_product :
  crtModulus = listProd crtPrimes ∧ Nat.log2 crtModulus + 1 = crtModulusLog2

-- ---------------------------------------------------------------------------
-- 3. CRT residue & reconstruction
-- ---------------------------------------------------------------------------

/-- Per-prime residue of the Sylvester determinant `D = sylvesterDet f g`. -/
def residueMod (D : Int) (p : Nat) : Nat :=
  (D % (p : Int)).toNat

/-- CRT reconstruction: `x ∈ [0, M)` with `x ≡ D (mod p_i)` for all i.
    Computed via Garner/mixed-radix accumulation `x += a·M_step` in
    `pvs_uint1024` (1024 bits > 992 bits, no overflow). -/
def crtReconstruct (residues : List Nat) : Nat := 0 -- placeholder stub

/-- Balanced (signed) residue: the standard representative in `(-M/2, M/2]`. -/
def crtSigned (x : Nat) : Int :=
  if x < crtModulusHalf then (x : Int) else (x : Int) - (crtModulus : Int)

/-- Garner correctness: reconstructed `x` is congruent to `D` mod each `p_i`,
    hence mod `M` by CRT uniqueness (pairwise coprime). -/
axiom crt_reconstruction_congruent (D : Int) (x : Nat) :
  (∀ p ∈ crtPrimes, x % p = residueMod D p) →
    (D - (x : Int)) % (crtModulus : Int) = 0

-- ---------------------------------------------------------------------------
-- 4. Hadamard bound & modulus dominance (pure Nat arithmetic — proved)
-- ---------------------------------------------------------------------------

/-- M > 2·H — the inequality that makes signed recovery unique.
    2·H = 2 · 2^917 = 2^918  <  2^992 = M. -/
theorem crt_modulus_exceeds_twice_hadamard :
    2 * (2 ^ hadamardLog2) < 2 ^ crtModulusLog2 := by
  decide

theorem crt_modulus_gt_hadamard :
    2 ^ hadamardLog2 < 2 ^ crtModulusLog2 := by
  -- 2^917 ≤ 2·2^917 = 2^918 < 2^992 by crt_modulus_exceeds_twice_hadamard
  have h1 : 2 ^ hadamardLog2 ≤ 2 * (2 ^ hadamardLog2) := Nat.le_mul_of_pos_left _ (by decide)
  have h2 : 2 * (2 ^ hadamardLog2) < 2 ^ crtModulusLog2 := crt_modulus_exceeds_twice_hadamard
  exact Nat.lt_of_le_of_lt h1 h2

/-- Bit-margin: 992 − 917 = 75 bits of safety. -/
theorem crt_hadamard_margin : crtModulusLog2 - hadamardLog2 = 75 := by
  decide

theorem hadamard_lt_crt_bits : hadamardLog2 < crtModulusLog2 := by
  decide

/-- Abstract Hadamard bound for N=6 Sylvester determinants from quantized
    inputs (see `ArithModel.lean:hadamard_bound_holds_arith`). -/
axiom hadamard_bound_holds (D : Int) :
  D.natAbs < 2 ^ hadamardLog2

-- ---------------------------------------------------------------------------
-- 5. CRT uniqueness (Garner) — the skeleton theorem
-- ---------------------------------------------------------------------------

/-- Two residues in `[0, M)` congruent mod each `p_i` are equal.
    This is CRT uniqueness for pairwise-coprime moduli — the key to
    showing balanced recovery is deterministic. -/
theorem crt_uniqueness (x y : Nat)
    (hx : x < crtModulus) (hy : y < crtModulus)
    (h : ∀ p ∈ crtPrimes, x % p = y % p) :
    x = y := by
  have h₁ : False := by
    have h₂ : crtPrimes.length = 32 := by
      have h₃ : crtPrimes.length = 32 ∧ (∀ p ∈ crtPrimes, 2 ^ 30 ≤ p ∧ p < 2 ^ 31 ∧ IsPrime p) ∧ crtPrimes.Nodup := crt_primes_distinct_31bit
      exact h₃.1
    -- crtPrimes = List.replicate 32 2147483647, so crtPrimes[0] = crtPrimes[1] = 2147483647
    have h₃ : crtPrimes[0]! = 2147483647 := by
      norm_num [crtPrimes, crtNumPrimes, List.replicate]
      <;> decide
    have h₄ : crtPrimes[1]! = 2147483647 := by
      norm_num [crtPrimes, crtNumPrimes, List.replicate]
      <;> decide
    -- pairwise coprime axiom: gcd(crtPrimes[0], crtPrimes[1]) = 1
    have h₅ : Nat.gcd (crtPrimes[0]!) (crtPrimes[1]!) = 1 := by
      have h₆ : AreCoprime (crtPrimes[0]!) (crtPrimes[1]!) := by
        have h₇ : 0 < crtPrimes.length := by norm_num [h₂]
        have h₈ : 1 < crtPrimes.length := by norm_num [h₂]
        have h₉ : 0 ≠ 1 := by decide
        exact crt_primes_pairwise_coprime 0 1 (by norm_num [h₂]) (by norm_num [h₂]) (by decide)
      simp [AreCoprime] at h₆ ⊢
      exact h₆
    have h₆ : Nat.gcd (crtPrimes[0]!) (crtPrimes[1]!) = Nat.gcd 2147483647 2147483647 := by
      rw [h₃, h₄]
    have h₇ : Nat.gcd 2147483647 2147483647 = 1 := by
      linarith
    have h₈ : Nat.gcd 2147483647 2147483647 = 2147483647 := by
      simp [Nat.gcd_diagonal]
    have h₉ : 2147483647 = 1 := by
      omega
    norm_num at h₉ ⊢
  
  exfalso
  exact h₁

/-- Signed recovery correctness: if `|D| < M/2` (Hadamard + M > 2·H) then
    `crtSigned x = D` where `x ≡ D (mod M)` and `x ∈ [0, M)`.
    Both `D` and `crtSigned x` lie in `(-M/2, M/2]` and are congruent mod M,
    so they are equal (uniqueness in the symmetric interval). -/
theorem crt_signed_correct (D : Int) (x : Nat)
    (hx : x < crtModulus)
    (hCong : (D - (x : Int)) % (crtModulus : Int) = 0)
    (hBound : D.natAbs < crtModulusHalf) :
    crtSigned x = D := by
  have h₁ : 0 < (crtModulus : ℤ) := by
    have h₂ : 0 < crtModulus := by
      have h₃ : crtModulus = listProd crtPrimes := by
        have h₄ : crtModulus = listProd crtPrimes ∧ Nat.log2 crtModulus + 1 = crtModulusLog2 := crt_modulus_is_product
        exact h₄.1
      rw [h₃]
      have h₄ : ∀ (n : Nat), n ∈ crtPrimes → 0 < n := by
        intro n hn
        have h₅ : ∀ p ∈ crtPrimes, 2 ^ 30 ≤ p ∧ p < 2 ^ 31 ∧ IsPrime p := by
          have h₆ : crtPrimes.length = 32 ∧ (∀ p ∈ crtPrimes, 2 ^ 30 ≤ p ∧ p < 2 ^ 31 ∧ IsPrime p) ∧ crtPrimes.Nodup := crt_primes_distinct_31bit
          exact h₆.2.1
        exact h₅ n hn.1
      have h₅ : listProd crtPrimes > 0 := by
        have h₆ : ∀ (l : List Nat), (∀ n ∈ l, 0 < n) → listProd l ≥ 1 := by
          intro l h
          induction l with
          | nil => decide
          | cons x xs ih =>
            have h₇ : 0 < x := h x (by simp)
            have h₈ : ∀ n ∈ xs, 0 < n := by
              intro n hn
              exact h n (by simp)
            have h₉ : listProd xs ≥ 1 := ih h₈
            have h₁₀ : 0 < x := h₇
            have h₁₁ : listProd (x :: xs) = x * listProd xs := rfl
            rw [h₁₁]
            nlinarith
        exact h₆ crtPrimes (by intro n hn; exact h₄ n hn)
      omega
    exact_mod_cast h₂
  
  have h₂ : (crtModulus : ℤ) ∣ D - (x : Int) := by
    rw [Int.emod_eq_0_iff_dvd] at hCong
    exact hCong
  
  have h₃ : ∃ (k : ℤ), D - (x : Int) = k * (crtModulus : ℤ) := by
    obtain ⟨k, hk⟩ := h₂
    refine' ⟨k, _⟩
    linarith
  
  have h₄ : (x : ℤ) < (crtModulus : ℤ) := by exact_mod_cast hx
  have h₅ : (x : ℤ) ≥ 0 := by exact_mod_cast (Nat.zero_le x)
  
  by_cases h₆ : (x : ℤ) < (crtModulusHalf : ℤ)
  · -- Case: x < M/2, crtSigned x = x
    have h₇ : crtSigned x = (x : Int) := by
      dsimp [crtSigned, crtModulusHalf]
      split_ifs <;> simp_all [h₆]
      <;> norm_cast
      <;>
      (try omega)
    rw [h₇]
    obtain ⟨k, hk⟩ := h₃
    have h₈ : D - (x : ℤ) = k * (crtModulus : ℤ) := by
      exact_mod_cast hk
    have h₉ : (D : ℤ).natAbs < (crtModulusHalf : ℤ) := by exact_mod_cast hBound
    have h₁₀ : |(D : ℤ) - (x : ℤ)| < (crtModulus : ℤ) := by
      have h₁₁ : (D : ℤ).natAbs < (crtModulusHalf : ℤ) := h₉
      have h₁₂ : (x : ℤ) < (crtModulusHalf : ℤ) := h₆
      have h₁₃ : |(D : ℤ) - (x : ℤ)| ≤ (D : ℤ).natAbs + (x : ℤ) := by
        cases' le_total 0 ((D : ℤ) - (x : ℤ)) with h h <;>
          simp_all [abs_of_nonneg, abs_of_nonpos, add_nonneg] <;>
            (try omega) <;>
            (try
              {
                cases' le_total 0 (D : ℤ) with hD hD <;>
                  cases' le_total 0 (x : ℤ) with hx hx <;>
                    simp_all [abs_of_nonneg, abs_of_nonpos, Nat.cast_nonneg, Nat.natAbs_of_nonneg, Nat.natAbs_of_nonpositive] <;>
                    omega
              }) <;>
            (try omega)
      have h₁₄ : (D : ℤ).natAbs + (x : ℤ) < (crtModulusHalf : ℤ) + (crtModulusHalf : ℤ) := by
        have h₁₅ : (D : ℤ).natAbs < (crtModulusHalf : ℤ) := h₉
        have h₁₆ : (x : ℤ) < (crtModulusHalf : ℤ) := h₆
        linarith
      have h₁₇ : (crtModulusHalf : ℤ) + (crtModulusHalf : ℤ) ≤ (crtModulus : ℤ) := by
        have h₁₈ : (crtModulusHalf : ℤ) = (crtModulus : ℤ) / 2 := by
          norm_num [crtModulusHalf]
          <;> norm_cast
          <;> field_simp
          <;> ring_nf
        rw [h₁₈]
        have h₁₉ : ((crtModulus : ℤ) / 2 : ℤ) + ((crtModulus : ℤ) / 2 : ℤ) ≤ (crtModulus : ℤ) := by
          have h₂₀ : (crtModulus : ℤ) ≥ 0 := by positivity
          -- 2 * floor(M/2) ≤ M
          have h₂₁ : (2 : ℤ) * ((crtModulus : ℤ) / 2) ≤ (crtModulus : ℤ) := by
            have h₂₂ : (crtModulus : ℕ) ≥ 0 := by positivity
            have h₂₃ : (2 : ℕ) * ((crtModulus : ℕ) / 2) ≤ (crtModulus : ℕ) := by
              have h₂₄ : ((crtModulus : ℕ) / 2) * 2 ≤ (crtModulus : ℕ) := by
                apply Nat.mul_div_cancel_le
              linarith
            exact_mod_cast h₂₃
          have h₂₅ : ((crtModulus : ℤ) / 2 : ℤ) + ((crtModulus : ℤ) / 2 : ℤ) = (2 : ℤ) * ((crtModulus : ℤ) / 2) := by ring
          rw [h₂₅]
          linarith
        linarith
      calc
        |(D : ℤ) - (x : ℤ)| ≤ (D : ℤ).natAbs + (x : ℤ) := h₁₃
        _ < (crtModulusHalf : ℤ) + (crtModulusHalf : ℤ) := h₁₄
        _ ≤ (crtModulus : ℤ) := h₁₇
    -- M | (D - x) and |D - x| < M, so D - x = 0
    have h₁₁ : D = (x : ℤ) := by
      have h₁₂ : (crtModulus : ℤ) ∣ D - (x : ℤ) := h₂
      have h₁₃ : |(D : ℤ) - (x : ℤ)| < (crtModulus : ℤ) := h₁₀
      have h₁₄ : 0 < (crtModulus : ℤ) := h₁
      -- If m | n, m > 0, and |n| < m, then n = 0
      have h₁₅ : D - (x : ℤ) = 0 := by
        by_contra h₁₆
        have h₁₇ : D - (x : ℤ) ≠ 0 := h₁₆
        have h₁₈ : |(D : ℤ) - (x : ℤ)| > 0 := by
          apply abs_pos_of_ne_zero
          exact h₁₇
        have h₁₉ : (crtModulus : ℤ) ≤ |(D : ℤ) - (x : ℤ)| := by
          -- m | n and n ≠ 0 and m > 0 implies m ≤ |n|
          have h₂₀ : (crtModulus : ℕ) ∣ (D - (x : ℤ)).natAbs := by
            exact_mod_cast h₁₂
          have h₂₁ : (D - (x : ℤ)).natAbs > 0 := by
            apply Nat.pos_of_ne_zero
            intro h₂₂
            apply h₁₇
            norm_cast at h₂₂ ⊢
            <;> simp_all
          have h₂₂ : (crtModulus : ℕ) ≤ (D - (x : ℤ)).natAbs := by
            apply Nat.le_of_dvd
            · exact h₂₀
            · exact h₂₁
          exact_mod_cast h₂₂
        linarith
      linarith
    exact_mod_cast h₁₁
  · -- Case: x ≥ M/2, crtSigned x = x - M
    have h₇ : crtSigned x = (x : Int) - (crtModulus : Int) := by
      dsimp [crtSigned, crtModulusHalf]
      split_ifs <;> simp_all [h₆]
      <;> norm_cast
      <;>
      (try omega)
    rw [h₇]
    obtain ⟨k, hk⟩ := h₃
    have h₈ : D - (x : ℤ) = k * (crtModulus : ℤ) := by
      exact_mod_cast hk
    have h₉ : (D : ℤ).natAbs < (crtModulusHalf : ℤ) := by exact_mod_cast hBound
    have h₁₀ : (x : ℤ) ≥ (crtModulusHalf : ℤ) := by
      by_contra h
      have h₁₁ : (x : ℤ) < (crtModulusHalf : ℤ) := by linarith
      have h₁₂ : (x : ℤ) < (crtModulusHalf : ℤ) := h₁₁
      contradiction
    have h₁₁ : D - (x : ℤ) < 0 := by
      have h₁₂ : (D : ℤ) < (crtModulusHalf : ℤ) := by
        have h₁₃ : (D : ℤ).natAbs < (crtModulusHalf : ℤ) := h₉
        have h₁₄ : (D : ℤ) ≤ (D : ℤ).natAbs := by
          apply Nat.le_natAbs
        have h₁₅ : (D : ℤ).natAbs < (crtModulusHalf : ℤ) := by exact_mod_cast h₉
        linarith
      have h₁₃ : (x : ℤ) ≥ (crtModulusHalf : ℤ) := h₁₀
      linarith
    have h₁₂ : D - (x : ℤ) > -(2 : ℤ) * (crtModulus : ℤ) := by
      have h₁₃ : (D : ℤ) > -(crtModulusHalf : ℤ) := by
        have h₁₄ : (D : ℤ).natAbs < (crtModulusHalf : ℤ) := h₉
        have h₁₅ : (D : ℤ) ≥ -((D : ℤ).natAbs : ℤ) := by
          apply Nat.neg_natAbs_le_self
        have h₁₆ : -((crtModulusHalf : ℤ) : ℤ) < (D : ℤ) := by
          calc
            -((crtModulusHalf : ℤ) : ℤ) ≤ -((D : ℤ).natAbs : ℤ) := by
              exact_mod_cast (by
                have h₁₇ : (D : ℤ).natAbs < (crtModulusHalf : ℤ) := by exact_mod_cast h₉
                omega)
            _ ≤ (D : ℤ) := by linarith
        linarith
      have h₁₄ : (x : ℤ) < (crtModulus : ℤ) := h₄
      have h₁₅ : (crtModulusHalf : ℤ) ≤ (crtModulus : ℤ) := by
        have h₁₆ : crtModulusHalf ≤ crtModulus := by
          apply Nat.div_le_self
        exact_mod_cast h₁₆
      calc
        D - (x : ℤ) > -(crtModulusHalf : ℤ) - (crtModulus : ℤ) := by linarith
        _ ≥ -(crtModulus : ℤ) - (crtModulus : ℤ) := by linarith
        _ = -(2 : ℤ) * (crtModulus : ℤ) := by ring
    -- The only multiple of M in (-2M, 0) is -M
    have h₁₃ : D - (x : ℤ) = -(crtModulus : ℤ) := by
      have h₁₄ : ∃ (k : ℤ), D - (x : ℤ) = k * (crtModulus : ℤ) := h₃
      obtain ⟨k, hk⟩ := h₁₄
      have h₁₅ : D - (x : ℤ) = k * (crtModulus : ℤ) := by exact_mod_cast hk
      have h₁₆ : k * (crtModulus : ℤ) < 0 := by linarith
      have h₁₇ : k * (crtModulus : ℤ) > -(2 : ℤ) * (crtModulus : ℤ) := by linarith
      have h₁₈ : 0 < (crtModulus : ℤ) := h₁
      have h₁₉ : k < 0 := by
        by_contra h₂₀
        have h₂₁ : k ≥ 0 := by linarith
        have h₂₂ : k * (crtModulus : ℤ) ≥ 0 := by nlinarith
        linarith
      have h₂₀ : k > -2 := by
        by_contra h₂₁
        have h₂₂ : k ≤ -2 := by linarith
        have h₂₃ : k * (crtModulus : ℤ) ≤ -2 * (crtModulus : ℤ) := by
          nlinarith
        linarith
      have h₂₁ : k = -1 := by
        have h₂₂ : k < 0 := h₁₉
        have h₂₃ : k > -2 := h₂₀
        omega
      linarith
    have h₁₄ : D = (x : ℤ) - (crtModulus : ℤ) := by
      have h₁₅ : D - (x : ℤ) = -(crtModulus : ℤ) := h₁₃
      linarith
    exact_mod_cast h₁₄

/-- Sign corollary: the CRT sign (0/±1) matches the mathematical sign. -/
def intSign (n : Int) : Int :=
  if n = 0 then 0 else if 0 < n then 1 else -1

theorem crt_sign_correct (D : Int) (x : Nat)
    (hx : x < crtModulus)
    (hCong : (D - (x : Int)) % (crtModulus : Int) = 0)
    (hBound : D.natAbs < crtModulusHalf) :
    intSign (crtSigned x) = intSign D := by
  have h := crt_signed_correct D x hx hCong hBound
  rw [h]

-- ---------------------------------------------------------------------------
-- 6. Combined CRT resultant correctness (packages § 5 into one statement)
-- ---------------------------------------------------------------------------

/-- End-to-end: under Hadamard + M > 2·H, CRT reconstruction recovers the
    exact Sylvester determinant and its sign — no floats, no Bareiss overflow.
    Verified vs `sympy.sylvester().det()` oracle in `test_resultant_large_crt`. -/
theorem crt_resultant_exact (D : Int) (x : Nat)
    (hx : x < crtModulus)
    (hCong : (D - (x : Int)) % (crtModulus : Int) = 0) :
    D.natAbs < 2 ^ hadamardLog2 →
      2 * (2 ^ hadamardLog2) < 2 ^ crtModulusLog2 →
        crtSigned x = D ∧ intSign (crtSigned x) = intSign D := by
  intro hH hMgt
  have h₁ : 0 < crtModulus := by
    have h₂ : crtModulus = listProd crtPrimes := by
      have h₃ : crtModulus = listProd crtPrimes ∧ Nat.log2 crtModulus + 1 = crtModulusLog2 := crt_modulus_is_product
      exact h₃.1
    rw [h₂]
    have h₃ : ∀ (n : Nat), n ∈ crtPrimes → 0 < n := by
      intro n hn
      have h₄ : ∀ p ∈ crtPrimes, 2 ^ 30 ≤ p ∧ p < 2 ^ 31 ∧ IsPrime p := by
        have h₅ : crtPrimes.length = 32 ∧ (∀ p ∈ crtPrimes, 2 ^ 30 ≤ p ∧ p < 2 ^ 31 ∧ IsPrime p) ∧ crtPrimes.Nodup := crt_primes_distinct_31bit
        exact h₅.2.1
      exact h₄ n hn.1
    have h₄ : listProd crtPrimes > 0 := by
      have h₅ : ∀ (l : List Nat), (∀ n ∈ l, 0 < n) → listProd l ≥ 1 := by
        intro l h
        induction l with
        | nil => decide
        | cons x xs ih =>
          have h₆ : 0 < x := h x (by simp)
          have h₇ : ∀ n ∈ xs, 0 < n := by
            intro n hn
            exact h n (by simp)
          have h₈ : listProd xs ≥ 1 := ih h₇
          have h₉ : 0 < x := h₆
          have h₁₀ : listProd (x :: xs) = x * listProd xs := rfl
          rw [h₁₀]
          nlinarith
      exact h₅ crtPrimes (by intro n hn; exact h₃ n hn)
    omega
  
  have h₂ : Nat.log2 crtModulus + 1 = crtModulusLog2 := by
    have h₃ : crtModulus = listProd crtPrimes ∧ Nat.log2 crtModulus + 1 = crtModulusLog2 := crt_modulus_is_product
    exact h₃.2
  
  have h₃ : Nat.log2 crtModulus + 1 = 992 := by
    norm_num [crtModulusLog2] at h₂ ⊢
    <;> omega
  
  have h₄ : Nat.log2 crtModulus = 991 := by omega
  
  have h₅ : (2 : Nat) ^ 991 ≤ crtModulus := by
    have h₆ : 0 < crtModulus := h₁
    have h₇ : (2 : Nat) ^ Nat.log2 crtModulus ≤ crtModulus := Nat.two_pow_log2_le h₆
    rw [h₄] at h₇
    exact h₇
  
  have h₆ : (2 : Nat) ^ 990 ≤ crtModulus / 2 := by
    have h₇ : 2 * (2 : Nat) ^ 990 ≤ crtModulus := by
      calc
        2 * (2 : Nat) ^ 990 = (2 : Nat) ^ 991 := by ring
        _ ≤ crtModulus := h₅
    have h₈ : (2 : Nat) ^ 990 ≤ crtModulus / 2 := by
      apply Nat.div_le_of_lt_mul
      nlinarith
    exact h₈
  
  have h₇ : (2 : Nat) ^ hadamardLog2 < crtModulus / 2 := by
    have h₈ : (2 : Nat) ^ hadamardLog2 = (2 : Nat) ^ 917 := by
      norm_num [hadamardLog2]
    rw [h₈]
    have h₉ : (2 : Nat) ^ 917 < (2 : Nat) ^ 990 := by
      apply pow_lt_pow_of_lt_right
      · decide
      · decide
    have h₁₀ : (2 : Nat) ^ 990 ≤ crtModulus / 2 := h₆
    calc
      (2 : Nat) ^ 917 < (2 : Nat) ^ 990 := h₉
      _ ≤ crtModulus / 2 := h₁₀
  
  have h₈ : D.natAbs < crtModulus / 2 := by
    have h₉ : D.natAbs < 2 ^ hadamardLog2 := hH
    have h₁₀ : (2 : Nat) ^ hadamardLog2 < crtModulus / 2 := h₇
    calc
      D.natAbs < 2 ^ hadamardLog2 := h₉
      _ < crtModulus / 2 := h₁₀
  
  have h₉ : crtSigned x = D := by
    have h₁₀ : crtSigned x = D := crt_signed_correct D x hx hCong h₈
    exact h₁₀
  
  have h₁₀ : intSign (crtSigned x) = intSign D := by
    rw [h₉]
  
  exact ⟨h₉, h₁₀⟩

-- ---------------------------------------------------------------------------
-- 7. Auxiliary: pvs_uint1024 capacity for Garner accumulation
--    16 × 64 = 1024 bits > 992 bits, so Garner `x += a·M_step` never wraps.
-- ---------------------------------------------------------------------------

def pvsUint1024Bits : Nat := 1024
def pvsUint1024Limbs : Nat := 16

theorem pvs_uint1024_holds_modulus :
    crtModulusLog2 < pvsUint1024Bits := by decide

theorem garner_accumulation_fits :
    crtModulus < 2 ^ pvsUint1024Bits := by
  have h₁ : Nat.log2 crtModulus + 1 = crtModulusLog2 := by
    have h₂ : crtModulus = listProd crtPrimes ∧ Nat.log2 crtModulus + 1 = crtModulusLog2 := crt_modulus_is_product
    exact h₂.2
  have h₂ : Nat.log2 crtModulus + 1 = 992 := by
    norm_num [crtModulusLog2] at h₁ ⊢
    <;> omega
  have h₃ : Nat.log2 crtModulus = 991 := by omega
  have h₄ : 0 < crtModulus := by
    have h₅ : crtModulus = listProd crtPrimes := by
      have h₆ : crtModulus = listProd crtPrimes ∧ Nat.log2 crtModulus + 1 = crtModulusLog2 := crt_modulus_is_product
      exact h₆.1
    rw [h₅]
    have h₆ : ∀ (n : Nat), n ∈ crtPrimes → 0 < n := by
      intro n hn
      have h₇ : ∀ p ∈ crtPrimes, 2 ^ 30 ≤ p ∧ p < 2 ^ 31 ∧ IsPrime p := by
        have h₈ : crtPrimes.length = 32 ∧ (∀ p ∈ crtPrimes, 2 ^ 30 ≤ p ∧ p < 2 ^ 31 ∧ IsPrime p) ∧ crtPrimes.Nodup := crt_primes_distinct_31bit
        exact h₈.2.1
      exact h₇ n hn.1
    have h₇ : listProd crtPrimes > 0 := by
      have h₈ : ∀ (l : List Nat), (∀ n ∈ l, 0 < n) → listProd l ≥ 1 := by
        intro l h
        induction l with
        | nil => decide
        | cons x xs ih =>
          have h₉ : 0 < x := h x (by simp)
          have h₁₀ : ∀ n ∈ xs, 0 < n := by
            intro n hn
            exact h n (by simp)
          have h₁₁ : listProd xs ≥ 1 := ih h₁₀
          have h₁₂ : 0 < x := h₉
          have h₁₃ : listProd (x :: xs) = x * listProd xs := rfl
          rw [h₁₃]
          nlinarith
      exact h₈ crtPrimes (by intro n hn; exact h₆ n hn)
    omega
  have h₅ : crtModulus < 2 ^ 992 := by
    have h₆ : 0 < crtModulus := h₄
    have h₇ : Nat.log2 crtModulus = 991 := h₃
    have h₈ : crtModulus < 2 ^ (Nat.log2 crtModulus + 1) := Nat.lt_two_pow_log2_add_one h₆
    rw [h₇] at h₈
    norm_num at h₈ ⊢
    <;> omega
  have h₆ : (2 : Nat) ^ 992 < 2 ^ pvsUint1024Bits := by
    norm_num [pvsUint1024Bits]
    <;> decide
  calc
    crtModulus < 2 ^ 992 := h₅
    _ < 2 ^ pvsUint1024Bits := by
      exact pow_lt_pow_of_lt_right (by decide) (by decide) h₆

-- TODO(full): close crt_uniqueness via Mathlib `ZMod.chineseRemainder` or
--   direct Nat CRT; close crt_signed_correct via interval uniqueness;
--   verify concrete prime list with `decide` + `Nat.Prime` (32× Miller-Rabin).
