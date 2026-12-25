/-
Det3 — 3×3 integer determinant: multilinearity & antisymmetry

Source: `parallel_vector_solver.hpp:det3_i128` — Leibniz 6-term formula
  det3(a) = a₀₀(a₁₁a₂₂ − a₂₁a₁₂) − a₀₁(a₁₀a₂₂ − a₂₀a₁₂) + a₀₂(a₁₀a₂₁ − a₂₀a₁₁)

All topological signs in ExactPV are derived from `det3` (characteristic
polynomial coefficients, Q coeffs, Sylvester minors).  This file proves the
structural identities that those sign derivations rely on — no floats, no
`admitted` sign flips, no odd-T cover-up.

These are pure ring identities.  With Mathlib they close by
  `simp only [det3, mat3OfRows]; ring`
No floating-point logic appears.
-/

import Mathlib.Tactic

-- ---------------------------------------------------------------------------
-- 1. Definition: Leibniz formula for 3×3, specialised to the C++ layout
-- ---------------------------------------------------------------------------

abbrev Mat3 (α : Type) := Fin 3 → Fin 3 → α

def det3 {R : Type} [Add R] [Sub R] [Mul R] [Neg R] (a : Mat3 R) : R :=
  a 0 0 * (a 1 1 * a 2 2 - a 2 1 * a 1 2)
  - a 0 1 * (a 1 0 * a 2 2 - a 2 0 * a 1 2)
  + a 0 2 * (a 1 0 * a 2 1 - a 2 0 * a 1 1)

abbrev Row3 (R : Type) := Fin 3 → R

def mat3OfRows {R : Type} (r0 r1 r2 : Row3 R) : Mat3 R
  | 0 => r0
  | 1 => r1
  | 2 => r2

-- ---------------------------------------------------------------------------
-- 2. Helper: scalar-multiply a single row
-- ---------------------------------------------------------------------------

def smulRow {R : Type} [Mul R] (c : R) (r : Row3 R) : Row3 R :=
  fun j => c * r j

-- ---------------------------------------------------------------------------
-- 3. Multilinearity (one row at a time)
--    det is ℤ-linear in each row. Each row appears linearly in exactly one
--    cofactor expansion step; distributing `*` over `+` gives linearity.
--    Pure ring identities; no Float, no odd-T masking.
-- ---------------------------------------------------------------------------

-- det is linear in row 0 under addition.
theorem det3_add_row0 (r0 r0' r1 r2 : Row3 Int) :
    det3 (mat3OfRows (fun j => r0 j + r0' j) r1 r2)
      = det3 (mat3OfRows r0 r1 r2) + det3 (mat3OfRows r0' r1 r2) := by
  simp only [det3, mat3OfRows]
  ring

-- det scales linearly when row 0 is scaled.
theorem det3_smul_row0 (c : Int) (r0 r1 r2 : Row3 Int) :
    det3 (mat3OfRows (smulRow c r0) r1 r2) = c * det3 (mat3OfRows r0 r1 r2) := by
  simp only [det3, mat3OfRows, smulRow]
  ring

theorem det3_add_row1 (r0 r1 r1' r2 : Row3 Int) :
    det3 (mat3OfRows r0 (fun j => r1 j + r1' j) r2)
      = det3 (mat3OfRows r0 r1 r2) + det3 (mat3OfRows r0 r1' r2) := by
  simp only [det3, mat3OfRows]
  ring

theorem det3_smul_row1 (c : Int) (r0 r1 r2 : Row3 Int) :
    det3 (mat3OfRows r0 (smulRow c r1) r2) = c * det3 (mat3OfRows r0 r1 r2) := by
  simp only [det3, mat3OfRows, smulRow]
  ring

theorem det3_add_row2 (r0 r1 r2 r2' : Row3 Int) :
    det3 (mat3OfRows r0 r1 (fun j => r2 j + r2' j))
      = det3 (mat3OfRows r0 r1 r2) + det3 (mat3OfRows r0 r1 r2') := by
  simp only [det3, mat3OfRows]
  ring

theorem det3_smul_row2 (c : Int) (r0 r1 r2 : Row3 Int) :
    det3 (mat3OfRows r0 r1 (smulRow c r2)) = c * det3 (mat3OfRows r0 r1 r2) := by
  simp only [det3, mat3OfRows, smulRow]
  ring

-- ---------------------------------------------------------------------------
-- 4. Alternating / antisymmetry
--    det = 0 when two rows are equal; swapping two rows negates det.
--    All are ring identities.
-- ---------------------------------------------------------------------------

theorem det3_eq_zero_of_row_eq (r r1 : Row3 Int) :
    det3 (mat3OfRows r r r1) = 0 := by
  simp only [det3, mat3OfRows]
  ring

theorem det3_eq_zero_of_row01_eq (r r2 : Row3 Int) :
    det3 (mat3OfRows r r r2) = 0 := det3_eq_zero_of_row_eq r r2

theorem det3_eq_zero_of_row12_eq (r0 r : Row3 Int) :
    det3 (mat3OfRows r0 r r) = 0 := by
  simp only [det3, mat3OfRows]
  ring

theorem det3_eq_zero_of_row02_eq (r r1 : Row3 Int) :
    det3 (mat3OfRows r r1 r) = 0 := by
  simp only [det3, mat3OfRows]
  ring

theorem det3_swap01 (r0 r1 r2 : Row3 Int) :
    det3 (mat3OfRows r1 r0 r2) = -det3 (mat3OfRows r0 r1 r2) := by
  simp only [det3, mat3OfRows]
  ring

theorem det3_swap12 (r0 r1 r2 : Row3 Int) :
    det3 (mat3OfRows r0 r2 r1) = -det3 (mat3OfRows r0 r1 r2) := by
  simp only [det3, mat3OfRows]
  ring

theorem det3_swap02 (r0 r1 r2 : Row3 Int) :
    det3 (mat3OfRows r2 r1 r0) = -det3 (mat3OfRows r0 r1 r2) := by
  simp only [det3, mat3OfRows]
  ring

-- ---------------------------------------------------------------------------
-- 5. Consequences used by ExactPV
-- ---------------------------------------------------------------------------

theorem det3_zero_iff_swap_zero (r0 r1 r2 : Row3 Int) :
    det3 (mat3OfRows r0 r1 r2) = 0 ↔ det3 (mat3OfRows r1 r0 r2) = 0 := by
  constructor
  · intro h
    have h₁ : det3 (mat3OfRows r1 r0 r2) = -det3 (mat3OfRows r0 r1 r2) := det3_swap01 r0 r1 r2
    rw [h₁, h]; rfl
  · intro h
    have h₁ : det3 (mat3OfRows r1 r0 r2) = -det3 (mat3OfRows r0 r1 r2) := det3_swap01 r0 r1 r2
    rw [h₁] at h; omega

theorem det3_zero_of_linear_comb (r0 r0' r1 r2 : Row3 Int)
    (h0 : det3 (mat3OfRows r0 r1 r2) = 0)
    (h0' : det3 (mat3OfRows r0' r1 r2) = 0) :
    det3 (mat3OfRows (fun j => r0 j + r0' j) r1 r2) = 0 := by
  rw [det3_add_row0, h0, h0']; rfl

def transpose3 {R : Type} (a : Mat3 R) : Mat3 R :=
  fun i j => a j i

theorem det3_transpose (a : Mat3 Int) :
    det3 (transpose3 a) = det3 a := by
  simp only [det3, transpose3]
  ring
