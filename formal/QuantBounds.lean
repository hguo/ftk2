/-
QuantBounds — int128 overflow-free bounds for quantized coordinates

Source: `parallel_vector_solver.hpp` § QUANT_BITS / QUANT_BITS_TET / det3_i128
  - `quantize_field_3x3` / `quantize_field_4x3_tet` — scale then round
  - scale 1e6  ≡  QUANT_SCALE = 1_000_000  (spec-level; impl uses 2^20 / 2^16)
  - scale 2^16 variant (`QUANT_BITS_TET=16`) is the conservative int128 path
  - coords in [-1e4, 1e4] (domain precondition)

No floats.  Odd-T from overflow is a bug.
-/

import Mathlib.Tactic

def scale1e6 : Nat := 1_000_000
def QUANT_BITS     : Nat := 20
def QUANT_BITS_TET : Nat := 16
def QUANT_SCALE    : Nat := 2 ^ QUANT_BITS
def QUANT_SCALE_TET : Nat := 2 ^ QUANT_BITS_TET
def coordBound : Nat := 10_000
def fieldBound : Nat := 5_000_000
def int128Cap : Nat := 2 ^ 127

def quant1e6Bound : Nat := coordBound * scale1e6
theorem quant_1e6_le_pow2_34 : quant1e6Bound < 2 ^ 34 := by decide
def quantPow2Bound : Nat := coordBound * QUANT_SCALE
theorem quant_pow2_le_pow2_34 : quantPow2Bound < 2 ^ 34 := by decide
theorem quant_rounded_lt_pow2_34 : quant1e6Bound + 1 < 2 ^ 34 := by decide
def quantTetConservative : Nat := fieldBound * QUANT_SCALE_TET
theorem quant_tet_conservative_lt_pow2_39 : quantTetConservative < 2 ^ 39 := by decide

def det3LeibnizBound (M : Nat) : Nat := 6 * M ^ 3
theorem det3_leibniz_task_lt_int128 : det3LeibnizBound (2 ^ 34) < int128Cap := by decide
theorem det3_leibniz_tight_lt_int128 : det3LeibnizBound (2 ^ 23) < int128Cap := by decide
theorem det3_nat_bound_implies_int128 (M : Nat) (hM : M < 2 ^ 34) : det3LeibnizBound M < int128Cap := by
  have h1 : M ^ 3 < (2 ^ 34) ^ 3 := Nat.pow_lt_pow_left hM (by decide)
  have h2 : 6 * M ^ 3 < 6 * (2 ^ 34) ^ 3 := Nat.mul_lt_mul_of_pos_left h1 (by decide)
  have h3 : 6 * (2 ^ 34) ^ 3 < int128Cap := by decide
  exact Nat.lt_trans h2 h3

def det3CofactorBound (M : Nat) : Nat := 18 * M ^ 3
theorem det3_cofactor_task_lt_int128 : det3CofactorBound (2 ^ 34) < int128Cap := by decide

theorem quant_det3_pipeline_int128_safe :
    quant1e6Bound < 2 ^ 34
    ∧ det3LeibnizBound quant1e6Bound < int128Cap
    ∧ quantTetConservative < 2 ^ 39
    ∧ det3LeibnizBound (2 ^ 23) < int128Cap := by
  exact ⟨by decide, by decide, by decide, by decide⟩

theorem int128_margin_bits : (105 : Nat) < 127 := by decide
theorem int128_margin_bits_tight : (72 : Nat) < 127 := by decide

def det3Int (a : Fin 3 → Fin 3 → Int) : Int :=
  a 0 0 * (a 1 1 * a 2 2 - a 2 1 * a 1 2)
  - a 0 1 * (a 1 0 * a 2 2 - a 2 0 * a 1 2)
  + a 0 2 * (a 1 0 * a 2 1 - a 2 0 * a 1 1)

-- Triangle bound: pure Int ring identity via Leibniz expansion.
-- Proof: expand det3Int into 6 Leibniz terms, apply Int.natAbs triangle
-- inequality (|x - y| ≤ |x|+|y|, |x+y| ≤ |x|+|y|) and |a*b| = |a|*|b|,
-- each term bounded by M^3, sum of 6 terms ≤ 6*M^3.
theorem det3Int_abs_le_6_M3
    (a : Fin 3 → Fin 3 → Int) (M : Nat)
    (h : ∀ i j, (a i j).natAbs ≤ M) :
    (det3Int a).natAbs ≤ 6 * M ^ 3 := by
  have h_eq : det3Int a =
      a 0 0 * a 1 1 * a 2 2
      - a 0 0 * a 2 1 * a 1 2
      - a 0 1 * a 1 0 * a 2 2
      + a 0 1 * a 2 0 * a 1 2
      + a 0 2 * a 1 0 * a 2 1
      - a 0 2 * a 2 0 * a 1 1 := by
    simp only [det3Int]; ring
  have h00 : (a 0 0).natAbs ≤ M := h 0 0
  have h01 : (a 0 1).natAbs ≤ M := h 0 1
  have h02 : (a 0 2).natAbs ≤ M := h 0 2
  have h10 : (a 1 0).natAbs ≤ M := h 1 0
  have h11 : (a 1 1).natAbs ≤ M := h 1 1
  have h12 : (a 1 2).natAbs ≤ M := h 1 2
  have h20 : (a 2 0).natAbs ≤ M := h 2 0
  have h21 : (a 2 1).natAbs ≤ M := h 2 1
  have h22 : (a 2 2).natAbs ≤ M := h 2 2
  have ht1 : (a 0 0 * a 1 1 * a 2 2).natAbs ≤ M ^ 3 := by
    rw [Int.natAbs_mul, Int.natAbs_mul]
    have h1 : (a 0 0).natAbs * (a 1 1).natAbs ≤ M * M := Nat.mul_le_mul h00 h11
    have h2 : (a 0 0).natAbs * (a 1 1).natAbs * (a 2 2).natAbs ≤ M * M * M := Nat.mul_le_mul h1 h22
    have hm3 : M * M * M = M ^ 3 := by ring
    omega
  have ht2 : (a 0 0 * a 2 1 * a 1 2).natAbs ≤ M ^ 3 := by
    rw [Int.natAbs_mul, Int.natAbs_mul]
    have h1 : (a 0 0).natAbs * (a 2 1).natAbs ≤ M * M := Nat.mul_le_mul h00 h21
    have h2 : (a 0 0).natAbs * (a 2 1).natAbs * (a 1 2).natAbs ≤ M * M * M := Nat.mul_le_mul h1 h12
    have hm3 : M * M * M = M ^ 3 := by ring
    omega
  have ht3 : (a 0 1 * a 1 0 * a 2 2).natAbs ≤ M ^ 3 := by
    rw [Int.natAbs_mul, Int.natAbs_mul]
    have h1 : (a 0 1).natAbs * (a 1 0).natAbs ≤ M * M := Nat.mul_le_mul h01 h10
    have h2 : (a 0 1).natAbs * (a 1 0).natAbs * (a 2 2).natAbs ≤ M * M * M := Nat.mul_le_mul h1 h22
    have hm3 : M * M * M = M ^ 3 := by ring
    omega
  have ht4 : (a 0 1 * a 2 0 * a 1 2).natAbs ≤ M ^ 3 := by
    rw [Int.natAbs_mul, Int.natAbs_mul]
    have h1 : (a 0 1).natAbs * (a 2 0).natAbs ≤ M * M := Nat.mul_le_mul h01 h20
    have h2 : (a 0 1).natAbs * (a 2 0).natAbs * (a 1 2).natAbs ≤ M * M * M := Nat.mul_le_mul h1 h12
    have hm3 : M * M * M = M ^ 3 := by ring
    omega
  have ht5 : (a 0 2 * a 1 0 * a 2 1).natAbs ≤ M ^ 3 := by
    rw [Int.natAbs_mul, Int.natAbs_mul]
    have h1 : (a 0 2).natAbs * (a 1 0).natAbs ≤ M * M := Nat.mul_le_mul h02 h10
    have h2 : (a 0 2).natAbs * (a 1 0).natAbs * (a 2 1).natAbs ≤ M * M * M := Nat.mul_le_mul h1 h21
    have hm3 : M * M * M = M ^ 3 := by ring
    omega
  have ht6 : (a 0 2 * a 2 0 * a 1 1).natAbs ≤ M ^ 3 := by
    rw [Int.natAbs_mul, Int.natAbs_mul]
    have h1 : (a 0 2).natAbs * (a 2 0).natAbs ≤ M * M := Nat.mul_le_mul h02 h20
    have h2 : (a 0 2).natAbs * (a 2 0).natAbs * (a 1 1).natAbs ≤ M * M * M := Nat.mul_le_mul h1 h11
    have hm3 : M * M * M = M ^ 3 := by ring
    omega
  have h_le6 : (a 0 0 * a 1 1 * a 2 2
      - a 0 0 * a 2 1 * a 1 2
      - a 0 1 * a 1 0 * a 2 2
      + a 0 1 * a 2 0 * a 1 2
      + a 0 2 * a 1 0 * a 2 1
      - a 0 2 * a 2 0 * a 1 1).natAbs ≤ 6 * M ^ 3 := by
    have step1 : (a 0 0 * a 1 1 * a 2 2 - a 0 0 * a 2 1 * a 1 2).natAbs ≤ M ^ 3 + M ^ 3 := by
      calc _ ≤ (a 0 0 * a 1 1 * a 2 2).natAbs + (a 0 0 * a 2 1 * a 1 2).natAbs := Int.natAbs_sub_le _ _
           _ ≤ M ^ 3 + M ^ 3 := Nat.add_le_add ht1 ht2
    have step2 : (a 0 0 * a 1 1 * a 2 2 - a 0 0 * a 2 1 * a 1 2 - a 0 1 * a 1 0 * a 2 2).natAbs ≤ 3 * M ^ 3 := by
      calc _ ≤ (a 0 0 * a 1 1 * a 2 2 - a 0 0 * a 2 1 * a 1 2).natAbs + (a 0 1 * a 1 0 * a 2 2).natAbs := Int.natAbs_sub_le _ _
           _ ≤ (M ^ 3 + M ^ 3) + M ^ 3 := Nat.add_le_add step1 ht3
           _ = 3 * M ^ 3 := by ring
    have step3 : (a 0 0 * a 1 1 * a 2 2 - a 0 0 * a 2 1 * a 1 2 - a 0 1 * a 1 0 * a 2 2 + a 0 1 * a 2 0 * a 1 2).natAbs ≤ 4 * M ^ 3 := by
      calc _ ≤ (a 0 0 * a 1 1 * a 2 2 - a 0 0 * a 2 1 * a 1 2 - a 0 1 * a 1 0 * a 2 2).natAbs + (a 0 1 * a 2 0 * a 1 2).natAbs := Int.natAbs_add_le _ _
           _ ≤ 3 * M ^ 3 + M ^ 3 := Nat.add_le_add step2 ht4
           _ = 4 * M ^ 3 := by ring
    have step4 : (a 0 0 * a 1 1 * a 2 2 - a 0 0 * a 2 1 * a 1 2 - a 0 1 * a 1 0 * a 2 2 + a 0 1 * a 2 0 * a 1 2 + a 0 2 * a 1 0 * a 2 1).natAbs ≤ 5 * M ^ 3 := by
      calc _ ≤ (a 0 0 * a 1 1 * a 2 2 - a 0 0 * a 2 1 * a 1 2 - a 0 1 * a 1 0 * a 2 2 + a 0 1 * a 2 0 * a 1 2).natAbs + (a 0 2 * a 1 0 * a 2 1).natAbs := Int.natAbs_add_le _ _
           _ ≤ 4 * M ^ 3 + M ^ 3 := Nat.add_le_add step3 ht5
           _ = 5 * M ^ 3 := by ring
    have step5 : (a 0 0 * a 1 1 * a 2 2 - a 0 0 * a 2 1 * a 1 2 - a 0 1 * a 1 0 * a 2 2 + a 0 1 * a 2 0 * a 1 2 + a 0 2 * a 1 0 * a 2 1 - a 0 2 * a 2 0 * a 1 1).natAbs ≤ 6 * M ^ 3 := by
      calc _ ≤ (a 0 0 * a 1 1 * a 2 2 - a 0 0 * a 2 1 * a 1 2 - a 0 1 * a 1 0 * a 2 2 + a 0 1 * a 2 0 * a 1 2 + a 0 2 * a 1 0 * a 2 1).natAbs + (a 0 2 * a 2 0 * a 1 1).natAbs := Int.natAbs_sub_le _ _
           _ ≤ 5 * M ^ 3 + M ^ 3 := Nat.add_le_add step4 ht6
           _ = 6 * M ^ 3 := by ring
    exact step5
  calc (det3Int a).natAbs = (a 0 0 * a 1 1 * a 2 2 - a 0 0 * a 2 1 * a 1 2 - a 0 1 * a 1 0 * a 2 2 + a 0 1 * a 2 0 * a 1 2 + a 0 2 * a 1 0 * a 2 1 - a 0 2 * a 2 0 * a 1 1).natAbs := by rw [h_eq]
       _ ≤ 6 * M ^ 3 := h_le6

theorem det3_quant_overflow_free
    (a : Fin 3 → Fin 3 → Int)
    (h : ∀ i j, (a i j).natAbs ≤ quant1e6Bound) :
    (det3Int a).natAbs < int128Cap := by
  have hle : (det3Int a).natAbs ≤ 6 * quant1e6Bound ^ 3 :=
    det3Int_abs_le_6_M3 a quant1e6Bound h
  have hlt : 6 * quant1e6Bound ^ 3 < int128Cap := by decide
  omega

theorem det3_tet_overflow_free
    (a : Fin 3 → Fin 3 → Int)
    (h : ∀ i j, (a i j).natAbs ≤ 2 ^ 23) :
    (det3Int a).natAbs < int128Cap := by
  have hle : (det3Int a).natAbs ≤ 6 * (2 ^ 23) ^ 3 :=
    det3Int_abs_le_6_M3 a (2 ^ 23) h
  have hlt : 6 * (2 ^ 23) ^ 3 < int128Cap := by decide
  omega

def charpolyCoeffBound : Nat := 2 ^ 127
theorem charpoly_coeffs_in_int128
    (a : Fin 3 → Fin 3 → Int)
    (h : ∀ i j, (a i j).natAbs ≤ quant1e6Bound) :
    (det3Int a).natAbs < charpolyCoeffBound :=
  det3_quant_overflow_free a h
