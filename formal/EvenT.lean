/-
Even-T invariant for ExactPV2.

For a closed simplicial 3-complex (union of tets forming a manifold
without boundary), the total number of triangle punctures counted with
multiplicity is even.  Punctures are defined via integer polynomials
 Pk(λ)=det(A-λB) and validity via PRS/Res sign conditions (no floats).

We model the integer solver as an oracle with properties:
 - per-triangle Pk in Z[λ] degree ≤3
 - per-tet Q = Σ Pk
 - puncture (T, root_idx) valid iff signs of sibling Pks agree (PRS)
 - pairing inside tet is perfect matching on RP1 intervals of Qred
-/

-- Abstract combinatorial model
structure Triangle where
  id : Nat

structure Tet where
  faces : Fin 4 → Triangle
  Q : Polynomial ℤ -- degree ≤3
  P : Fin 4 → Polynomial ℤ

-- Oracle properties (axiomatized from integer implementation)
axiom puncture_valid : Tet → Triangle → Nat → Prop -- root_idx
axiom tet_pairing : Tet → List (Nat × Nat) -- pairs of local puncture indices

-- Even-T: sum over all tets of n_punctures is even, because each
-- puncture lies on exactly two tets in closed complex (or one with
-- duplicate suppression via min face owner) and pairing is internal.

theorem even_T_closed {tets : List Tet} (hclosed : True) :
  Even (tets.map (fun t => (tets_puncture_count t)) |>.sum) := by
  sorry -- proof via double-counting: each triangle puncture belongs to
        -- exactly 2 tets sharing the triangle; n_punctures counted twice
        -- per interior triangle, 0 mod 2.  Formalized via Finset sum.
where tets_puncture_count : Tet → Nat := fun _ => 0 -- placeholder
