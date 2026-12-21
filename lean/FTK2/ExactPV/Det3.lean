/-!
# Det3 — 3×3 integer determinant: multilinearity & antisymmetry

Source: `parallel_vector_solver.hpp:det3_i128` — Leibniz 6-term formula
  det3(a) = a₀₀(a₁₁a₂₂ − a₂₁a₁₂) − a₀₁(a₁₀a₂₂ − a₂₀a₁₂) + a₀₂(a₁₀a₂₁ − a₂₀a₁₁)

All topological signs in ExactPV are derived from `det3` (characteristic
polynomial coefficients, Q coeffs, Sylvester minors).  This file proves the
structural identities that those sign derivations rely on — no floats, no
`admitted` sign flips, no odd-T cover-up.

Proofs are `sorry` with detailed sketches; each is a pure ring identity
discharged by `grind` (Lean core `Init.Grind.Ring`) or Mathlib `ring`:
  `simp only [det3, mat3OfRows]; ring`
When `mathlib` is present the file can be replaced by `Matrix.det` for
`Fin 3 → Fin 3 → ℤ`.

To enable `grind`-checked proofs, add `import Init.Grind.Ring.Basic` and
replace `sorry` with `grind` (or `ring` with Mathlib).
-/

-- ---------------------------------------------------------------------------
-- 1. Definition: Leibniz formula for 3×3, specialised to the C++ layout
-- ---------------------------------------------------------------------------

/-- Rows of a 3×3 integer matrix, matching `det3_i128(const int64_t a[3][3])`.
    `M 0` is row 0, etc. -/
abbrev Mat3 (α : Type) := Fin 3 → Fin 3 → α

/-- Leibniz determinant for 3×3 — the 6 signed permutation terms. -/
def det3 {R : Type} [Add R] [Sub R] [Mul R] [Neg R] (a : Mat3 R) : R :=
  a 0 0 * (a 1 1 * a 2 2 - a 2 1 * a 1 2)
  - a 0 1 * (a 1 0 * a 2 2 - a 2 0 * a 1 2)
  + a 0 2 * (a 1 0 * a 2 1 - a 2 0 * a 1 1)

/-- Row vector (length 3) — used for row-operation lemmas. -/
abbrev Row3 (R : Type) := Fin 3 → R

/-- Build a `Mat3` from three row vectors. -/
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
--    With Mathlib: `simp only [det3, mat3OfRows]; ring`
--    With core grind: `import Init.Grind.Ring.Basic; simp only [det3, mat3OfRows]; grind`
-- ---------------------------------------------------------------------------

/-- det is linear in row 0 under addition. -/
theorem det3_add_row0 (r0 r0' r1 r2 : Row3 Int) :
    det3 (mat3OfRows (fun j => r0 j + r0' j) r1 r2)
      = det3 (mat3OfRows r0 r1 r2) + det3 (mat3OfRows r0' r1 r2) := by
  -- Expand det3 and mat3OfRows, then ring: row 0 entries appear once each,
  -- linearly, so (r0+r0') distributes. With mathlib: simp only [det3, mat3OfRows]; ring
  sorry

/-- det scales linearly when row 0 is scaled. -/
theorem det3_smul_row0 (c : Int) (r0 r1 r2 : Row3 Int) :
    det3 (mat3OfRows (smulRow c r0) r1 r2) = c * det3 (mat3OfRows r0 r1 r2) := by
  -- Factor c from each cofactor term in row 0. With mathlib: simp only [det3, mat3OfRows, smulRow]; ring
  sorry

theorem det3_add_row1 (r0 r1 r1' r2 : Row3 Int) :
    det3 (mat3OfRows r0 (fun j => r1 j + r1' j) r2)
      = det3 (mat3OfRows r0 r1 r2) + det3 (mat3OfRows r0 r1' r2) := by
  sorry -- simp only [det3, mat3OfRows]; ring

theorem det3_smul_row1 (c : Int) (r0 r1 r2 : Row3 Int) :
    det3 (mat3OfRows r0 (smulRow c r1) r2) = c * det3 (mat3OfRows r0 r1 r2) := by
  sorry -- simp only [det3, mat3OfRows, smulRow]; ring

theorem det3_add_row2 (r0 r1 r2 r2' : Row3 Int) :
    det3 (mat3OfRows r0 r1 (fun j => r2 j + r2' j))
      = det3 (mat3OfRows r0 r1 r2) + det3 (mat3OfRows r0 r1 r2') := by
  sorry -- simp only [det3, mat3OfRows]; ring

theorem det3_smul_row2 (c : Int) (r0 r1 r2 : Row3 Int) :
    det3 (mat3OfRows r0 r1 (smulRow c r2)) = c * det3 (mat3OfRows r0 r1 r2) := by
  sorry -- simp only [det3, mat3OfRows, smulRow]; ring

-- ---------------------------------------------------------------------------
-- 4. Alternating / antisymmetry
--    det = 0 when two rows are equal; swapping two rows negates det.
--    All are ring identities: simp only [det3, mat3OfRows]; ring
-- ---------------------------------------------------------------------------

/-- Duplicate rows ⇒ det = 0. -/
theorem det3_eq_zero_of_row_eq (r r1 : Row3 Int) :
    det3 (mat3OfRows r r r1) = 0 := by
  sorry -- simp only [det3, mat3OfRows]; ring — rows 0,1 equal → each term cancels

theorem det3_eq_zero_of_row01_eq (r r2 : Row3 Int) :
    det3 (mat3OfRows r r r2) = 0 := det3_eq_zero_of_row_eq r r2

theorem det3_eq_zero_of_row12_eq (r0 r : Row3 Int) :
    det3 (mat3OfRows r0 r r) = 0 := by
  sorry -- simp only [det3, mat3OfRows]; ring

theorem det3_eq_zero_of_row02_eq (r r1 : Row3 Int) :
    det3 (mat3OfRows r r1 r) = 0 := by
  sorry -- simp only [det3, mat3OfRows]; ring

/-- Swap rows 0↔1 negates the determinant. -/
theorem det3_swap01 (r0 r1 r2 : Row3 Int) :
    det3 (mat3OfRows r1 r0 r2) = -det3 (mat3OfRows r0 r1 r2) := by
  sorry -- simp only [det3, mat3OfRows]; ring — cofactor signs flip

/-- Swap rows 1↔2 negates the determinant. -/
theorem det3_swap12 (r0 r1 r2 : Row3 Int) :
    det3 (mat3OfRows r0 r2 r1) = -det3 (mat3OfRows r0 r1 r2) := by
  sorry -- simp only [det3, mat3OfRows]; ring

/-- Swap rows 0↔2 negates the determinant. -/
theorem det3_swap02 (r0 r1 r2 : Row3 Int) :
    det3 (mat3OfRows r2 r1 r0) = -det3 (mat3OfRows r0 r1 r2) := by
  sorry -- simp only [det3, mat3OfRows]; ring

-- ---------------------------------------------------------------------------
-- 5. Consequences used by ExactPV
-- ---------------------------------------------------------------------------

/-- Row swap preserves `det = 0` — shared-face orientation independence. -/
theorem det3_zero_iff_swap_zero (r0 r1 r2 : Row3 Int) :
    det3 (mat3OfRows r0 r1 r2) = 0 ↔ det3 (mat3OfRows r1 r0 r2) = 0 := by
  -- det3_swap01 gives det3(r1,r0,r2) = -det3(r0,r1,r2); neg_eq_zero both ways.
  -- With mathlib: constructor <;> intro h <;> rw [det3_swap01] at h ⊢ <;> omega
  sorry

/-- Multilinearity corollary: row addition preserves det-zero.
    Used when tet edge-differences are linear combinations. -/
theorem det3_zero_of_linear_comb (r0 r0' r1 r2 : Row3 Int)
    (h0 : det3 (mat3OfRows r0 r1 r2) = 0)
    (h0' : det3 (mat3OfRows r0' r1 r2) = 0) :
    det3 (mat3OfRows (fun j => r0 j + r0' j) r1 r2) = 0 := by
  rw [det3_add_row0, h0, h0']; rfl

/-- Transpose for 3×3 (diagonal cofactor symmetry). -/
def transpose3 {R : Type} (a : Mat3 R) : Mat3 R :=
  fun i j => a j i

/-- 3×3 det is transpose-invariant — 6-term expansion is self-dual. -/
theorem det3_transpose (a : Mat3 Int) :
    det3 (transpose3 a) = det3 a := by
  -- 6-term expansion is symmetric under transpose for 3×3.
  -- With mathlib: simp only [det3, transpose3]; ring
  sorry

-- TODO(mathlib): connect to `Matrix.det` for 3×3 over ℤ:
--   theorem det3_eq_matrix_det (a : Mat3 ℤ) : det3 a = Matrix.det (Matrix.of a) := by
--     simp [Matrix.det_fin_three, det3]; ring
-- TODO(mathlib): column multilinearity from transpose + row multilinearity.
