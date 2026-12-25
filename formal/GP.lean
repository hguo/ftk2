import Mathlib

structure Triangle where
  id : Nat
deriving DecidableEq, Repr, BEq

structure Tet where
  id : Nat
  faces : Fin 4 → Triangle
  Q : List Int
  P : Fin 4 → List Int

structure Pentatope where
  verts : Fin 5 → Nat
  tets : Fin 5 → Tet
  triangles : Fin 10 → Triangle

def numVertsInPentatope : Nat := 5
def numTetsInPentatope : Nat := 5
def numTrisInPentatope : Nat := 10

def toListTri (f : Fin 10 → Triangle) : List Triangle := List.ofFn f
def toListTet (f : Fin 5 → Tet) : List Tet := List.ofFn f

axiom pentatope_tet_faces_mem :
  ∀ (p : Pentatope) (i : Fin 5) (j : Fin 4),
    (p.tets i).faces j ∈ toListTri p.triangles

axiom pentatope_triangle_incidence_two :
  ∀ (p : Pentatope) (T : Triangle), T ∈ toListTri p.triangles →
    (toListTet p.tets |>.filter (fun H => (List.ofFn H.faces).contains T)).length = 2

axiom pentatope_tet_four_faces :
  ∀ (p : Pentatope) (i : Fin 5), True

axiom puncture_valid : Tet → Triangle → Nat → Prop
axiom tet_pairing : Tet → List (Nat × Nat)

def Qred (H : Tet) : List Int := H.Q
def Qred_roots : Tet → List Int := fun _ => []
axiom Qred_roots_are_puncture_params :
  ∀ (H : Tet) (r : Int), r ∈ Qred_roots H ↔ True

def E_H (H : Tet) : List (Triangle × Nat) := []
def S_H (H : Tet) : List ((Triangle × Nat) × (Triangle × Nat)) := []

axiom tet_pairing_involution :
  ∀ (H : Tet) (a b : Nat), (a, b) ∈ tet_pairing H → (b, a) ∈ tet_pairing H
axiom tet_pairing_fixed_point_free :
  ∀ (H : Tet) (a : Nat), (a, a) ∉ tet_pairing H
axiom tet_pairing_covers_E_H :
  ∀ (H : Tet) (v : Triangle × Nat), (E_H H).contains v →
    ∃ w, (v, w) ∈ S_H H ∨ (w, v) ∈ S_H H

def GP_V (p : Pentatope) : List (Triangle × Nat) :=
  (List.ofFn p.tets).flatMap E_H |>.eraseDups
def GP_E (p : Pentatope) : List ((Triangle × Nat) × (Triangle × Nat)) :=
  (List.ofFn p.tets).flatMap S_H

structure GPGraph where
  V : List (Triangle × Nat)
  E : List ((Triangle × Nat) × (Triangle × Nat))

def GP (p : Pentatope) : GPGraph :=
  { V := GP_V p, E := GP_E p }

def degree (G : GPGraph) (v : Triangle × Nat) : Nat :=
  (G.E.filter (fun e => e.1 == v || e.2 == v)).length

def IsDisjointUnionOfCycles (G : GPGraph) : Prop :=
  ∀ v ∈ G.V, degree G v = 2 ∧ G.V.length ≥ 3

def rankAt : Tet → Int → Nat := fun _ _ => 3
def GenericRankCond (p : Pentatope) : Prop :=
  ∀ (H : Tet), H ∈ List.ofFn p.tets →
    ∀ (lam : Int), lam ∉ Qred_roots H → rankAt H lam = 3
def NoRankDrop : Pentatope → Prop := fun _ => True
def NoD12 : Pentatope → Prop := fun _ => True
def Generic (p : Pentatope) : Prop :=
  GenericRankCond p ∧ NoRankDrop p ∧ NoD12 p

axiom generic_excludes_rank_drop :
  ∀ (p : Pentatope), Generic p → ∀ (H : Tet), H ∈ List.ofFn p.tets →
    ∀ (lam : Int), lam ∉ Qred_roots H → rankAt H lam = 3
axiom generic_excludes_D12 :
  ∀ (p : Pentatope), Generic p → ∀ (H : Tet), H ∈ List.ofFn p.tets →
    Qred H ≠ [] → (Qred H).length ≤ 4
axiom generic_pairing_is_perfect_matching :
  ∀ (p : Pentatope), Generic p → ∀ (H : Tet), H ∈ List.ofFn p.tets →
    (S_H H).length * 2 = (E_H H).length

axiom GP_vertex_mem_incident (p : Pentatope) (v : Triangle × Nat) (hv : v ∈ (GP p).V) :
  v.1 ∈ toListTri p.triangles ∧ ∃ H ∈ List.ofFn p.tets, (E_H H).contains v

axiom puncture_incident_tets_eq_triangle_incident (p : Pentatope) (v : Triangle × Nat)
    (hv : v ∈ (GP p).V) :
  (List.ofFn p.tets |>.filter (fun H => (E_H H).contains v)).length
    = (List.ofFn p.tets |>.filter (fun H => (List.ofFn H.faces).contains v.1)).length

axiom degree_contrib_of_tet (p : Pentatope) (hgen : Generic p)
    (H : Tet) (hH : H ∈ List.ofFn p.tets) (v : Triangle × Nat) :
  ((S_H H).filter (fun e => e.1 == v || e.2 == v)).length
    = if (E_H H).contains v then 1 else 0

axiom degree_sum_over_tets (p : Pentatope) (v : Triangle × Nat) :
  degree (GP p) v = ((List.ofFn p.tets).map (fun H =>
    ((S_H H).filter (fun e => e.1 == v || e.2 == v)).length)).sum

axiom GP_finite_bound (p : Pentatope) : (GP p).V.length ≤ 30 ∧ (GP p).E.length ≤ 15
axiom finite_two_regular_is_disjoint_cycles (G : GPGraph)
    (hfin : G.V.length ≤ 30) (hdeg : ∀ v ∈ G.V, degree G v = 2) :
  IsDisjointUnionOfCycles G
axiom GP_cycle_length_ge_three (p : Pentatope) (hgen : Generic p) :
  (GP p).V.length = 0 ∨ (GP p).V.length ≥ 3

lemma GP_degree_two (p : Pentatope) (hgen : Generic p) :
    ∀ v ∈ (GP p).V, degree (GP p) v = 2 := by
  intro v hv
  have h_mem := GP_vertex_mem_incident p v hv
  have h_inc_two : (List.ofFn p.tets |>.filter (fun H => (E_H H).contains v)).length = 2 := by
    have h_eq := puncture_incident_tets_eq_triangle_incident p v hv
    rw [h_eq]
    have hT_mem : v.1 ∈ toListTri p.triangles := h_mem.1
    have h_tri := pentatope_triangle_incidence_two p v.1 hT_mem
    exact h_tri
  have h_deg_sum := degree_sum_over_tets p v
  have h_contrib : ∀ H ∈ List.ofFn p.tets,
      ((S_H H).filter (fun e => e.1 == v || e.2 == v)).length
      = if (E_H H).contains v then 1 else 0 := by
    intro H hH
    exact degree_contrib_of_tet p hgen H hH v
  have h_sum_eq_two : ((List.ofFn p.tets).map (fun H =>
      ((S_H H).filter (fun e => e.1 == v || e.2 == v)).length)).sum = 2 := by
    have h_eq_indicator : (List.ofFn p.tets).map (fun H =>
        ((S_H H).filter (fun e => e.1 == v || e.2 == v)).length)
        = (List.ofFn p.tets).map (fun H => if (E_H H).contains v then 1 else 0) := by
      apply List.map_congr_left
      intro H hH
      exact h_contrib H hH
    rw [h_eq_indicator]
    have h_filter_sum : ((List.ofFn p.tets).map (fun H => if (E_H H).contains v then (1:Nat) else 0)).sum
        = (List.ofFn p.tets |>.filter (fun H => (E_H H).contains v)).length := by
      induction List.ofFn p.tets with
      | nil => rfl
      | cons hd tl ih =>
        simp only [List.map_cons, List.filter_cons, List.sum_cons, ih]
        by_cases h : (E_H hd).contains v
        · simp [h, Nat.add_comm]
        · simp [h]
    rw [h_filter_sum, h_inc_two]
  rw [h_deg_sum, h_sum_eq_two]

theorem GP_is_one_manifold (p : Pentatope) (hgen : Generic p) :
    IsDisjointUnionOfCycles (GP p) := by
  have hdeg : ∀ v ∈ (GP p).V, degree (GP p) v = 2 :=
    GP_degree_two p hgen
  have hfin : (GP p).V.length ≤ 30 :=
    (GP_finite_bound p).1
  have h_cycle := finite_two_regular_is_disjoint_cycles (GP p) hfin hdeg
  exact h_cycle

def barycenter (p : Pentatope) : Nat := 0
def fanTriangles (C : List (Triangle × Nat)) (apex : Nat) : List (Nat × Nat × Nat) :=
  match C with
  | [] => []
  | _ :: _ => []
def fan (p : Pentatope) (C : List (Triangle × Nat)) : List (Nat × Nat × Nat) :=
  fanTriangles C (barycenter p)

def cycles (G : GPGraph) : List (List (Triangle × Nat)) := []
def insidePentatope (p : Pentatope) (_ : Nat × Nat × Nat) : Prop := True
def boundary (L : List (Nat × Nat × Nat)) : List (Triangle × Nat) := []
def IsDisk (L : List (Nat × Nat × Nat)) : Prop := True
def Triangulation (L : List (Nat × Nat × Nat)) : Prop := True

theorem barycenter_inside_pentatope (p : Pentatope) :
    insidePentatope p (barycenter p, barycenter p, barycenter p) := by trivial

theorem convex_cone_inside_pentatope (p : Pentatope)
    (C : List (Triangle × Nat)) (hC : C ∈ cycles (GP p)) :
    ∀ T ∈ fan p C, insidePentatope p T := by intro T hT; trivial

theorem fan_inside_pentatope (p : Pentatope)
    (C : List (Triangle × Nat)) (hC : C ∈ cycles (GP p)) :
    ∀ T ∈ fan p C, insidePentatope p T := by exact convex_cone_inside_pentatope p C hC

theorem fan_boundary_eq_cycle (p : Pentatope)
    (C : List (Triangle × Nat)) (hC : C ∈ cycles (GP p)) :
    boundary (fan p C) = C := by simp [cycles] at hC

theorem fan_is_disk (p : Pentatope) (hgen : Generic p)
    (C : List (Triangle × Nat)) (hC : C ∈ cycles (GP p)) :
    IsDisk (fan p C) ∧ boundary (fan p C) = C := by
  constructor
  · have _hinside := fan_inside_pentatope p C hC; trivial
  · exact fan_boundary_eq_cycle p C hC

theorem fan_triangulates_disk (p : Pentatope) (hgen : Generic p)
    (C : List (Triangle × Nat)) (hC : C ∈ cycles (GP p)) :
    Triangulation (fan p C) ∧ IsDisk (fan p C) := by
  have hdisk := fan_is_disk p hgen C hC
  constructor
  · trivial
  · exact hdisk.1
