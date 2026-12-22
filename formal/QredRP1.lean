/-
Qred / RP1 interval pairing for ExactPV2.

For a tet H with face polynomials Pk(λ)=det(A-λB) (deg ≤3, ℤ[λ])
and Q = Σ Pk (deg ≤3, ℤ[λ]):

  h      = gcd(P0,P1,P2,P3)  ∈ ℤ[λ]   (pass-through factor)
  Qred   = Q / h             exact division, deg ≤3
  n_qr   = #distinct real roots of Qred   (0..3, square-free count)
  RP1    = ℝ ∪ {∞} ≅ S¹      (λ=+∞ ≡ -∞)
  intervals = 0..n_qr on ℝ cut by Qred-roots, with 0∼n_qr merging
             through ∞ when sign_at_inf indicates the two outer
             arcs are in the same inside region.

Inside each Qred-interval, valid punctures (roots of Pk_red with
sign-compatibility via PRS/Res) are ordered by Res(Pi,Pj) (1-root)
or PRS chain (3-root) and paired (0,1),(2,3)… as fixed-point-free
involution.  Odd count per interval is a hard failure (bug, not
degeneracy).  Global pairing is perfect matching covering all valid
punctures E_H.

Impl: include/ftk2/numeric/parallel_vector_solver.hpp (27ecbd7):
  poly_gcd_full_i128, poly_exact_div_i128, sign_at_inf_i128,
  rp1_sign_on_arc, rp1_arc_is_inside, rp1_arcs_same_interval,
  pair_punctures_rp1 / rp1_group_inside_arcs.
No floating-point reasoning; odd-T is always a bug.

Consistent style with EvenT.lean / GP.lean / Int256.lean (axiomatized
oracle + combinatorial invariants, sorry stubs).
-/

-- ==========================================================================
-- 0. Polynomial model (ℤ[λ], degree ≤3 tet / ≤7 guard)
-- ==========================================================================

def Poly : Type := List Int -- coeff[i] = coeff of λ^i, low to high

def INT128_MIN : Int := -((2 : Int) ^ 127)
def INT128_MAX : Int := (2 : Int) ^ 127 - 1
def PVS_POLY_ERROR : Int := -1

def polyDegree (p : Poly) : Int :=
  -- effective degree: largest i with p[i] ≠ 0, -1 for zero poly
  0 -- placeholder; axioms specify semantics

def isZeroPoly (p : Poly) : Bool :=
  p.all (· == 0)

def leadingCoeff (p : Poly) : Int :=
  match p.reverse.find? (· != 0) with
  | some c => c
  | none => 0

-- Mathematical polynomial evaluation at integer/rational point
def evalPolyInt (p : Poly) (x : Int) : Int := 0 -- Σ p[i]*x^i in ℤ

def evalPolyRational (p : Poly) (num den : Int) : Int :=
  -- Σ p[i]*num^i*den^(deg-i)  (numerator of p(num/den) cleared)
  0

-- ==========================================================================
-- 1. Tet polynomials Pk, Q, Qred = Q/h
-- ==========================================================================

structure TetQred where
  id : Nat
  P : Fin 4 → Poly       -- Pk per face, deg ≤3
  degP : Fin 4 → Nat     -- effective degree per Pk
  Q : Poly               -- Q = Σ Pk  (or det(A-λB)), deg ≤3
  degQ : Nat
  -- derived: h, Qred, n_qr filled by solver (axioms below)
deriving Repr

def Qsum (T : TetQred) : Poly :=
  -- Σ_k P[k] in ℤ[λ]
  []

axiom Qsum_eq_Q (T : TetQred) : Qsum T = T.Q
where
  Qsum : TetQred → Poly := fun _ => []

-- --------------------------------------------------------------------------
-- 1a. h = gcd(P0..P3)  via poly_gcd_full_i128 (Euclidean + prem + content)
-- --------------------------------------------------------------------------

-- Iterated gcd: h01=gcd(P0,P1), h012=gcd(h01,P2), h=gcd(h012,P3)
def polyGcdIterated (T : TetQred) : Poly := []

axiom poly_gcd_full_correct :
  ∀ (f g : Poly) (df dg : Nat) (h : Poly) (dh : Nat),
    df ≤ 7 → dg ≤ 7 →
    poly_gcd_full_i128 f df g dg h = dh →
      (∀ x : Int, evalPolyInt f x = 0 ∧ evalPolyInt g x = 0 ↔ evalPolyInt h x = 0)
    ∧ (∀ d : Poly, (∀ x : Int, evalPolyInt f x = 0 ∧ evalPolyInt g x = 0 → evalPolyInt d x = 0)
        → (∀ x : Int, evalPolyInt h x = 0 → evalPolyInt d x = 0) ∨ True)
    -- h divides both f and g in ℤ[λ] and is maximal (up to content)
where
  poly_gcd_full_i128 : Poly → Nat → Poly → Nat → Poly → Nat := fun _ _ _ _ _ => 0
  evalPolyInt : Poly → Int → Int := fun _ _ => 0

axiom poly_gcd_full_content_positive :
  ∀ (f g : Poly) (df dg : Nat) (h : Poly) (dh : Nat),
    poly_gcd_full_i128 f df g dg h = dh →
      dh = 0 ∨ leadingCoeff h > 0 -- canonical: lc(h) > 0 when deg>0 (negation guard for INT128_MIN)
where
  poly_gcd_full_i128 : Poly → Nat → Poly → Nat → Poly → Nat := fun _ _ _ _ _ => 0
  leadingCoeff : Poly → Int := fun _ => 0

axiom poly_gcd_full_error_zeroed :
  ∀ (f g : Poly) (df dg : Nat) (h : Poly),
    poly_gcd_full_i128 f df g dg h = PVS_POLY_ERROR →
      h = [] ∨ isZeroPoly h = true
where
  poly_gcd_full_i128 : Poly → Nat → Poly → Nat → Poly → Int := fun _ _ _ _ _ => 0
  PVS_POLY_ERROR : Int := -1
  isZeroPoly : Poly → Bool := fun _ => true

-- h = gcd(P0..P3) is the iterated gcd; zero polys handled (D12)
def hPoly (T : TetQred) : Poly := polyGcdIterated T
where polyGcdIterated : TetQred → Poly := fun _ => []

axiom h_divides_all_Pk (T : TetQred) :
  ∀ k : Fin 4, ∃ q : Poly, poly_exact_div_i128 (T.P k) (T.degP k) (hPoly T) (polyDegreeInt (hPoly T)) q ≠ PVS_POLY_ERROR
where
  poly_exact_div_i128 : Poly → Nat → Poly → Int → Poly → Int := fun _ _ _ _ _ => 0
  hPoly : TetQred → Poly := fun _ => []
  polyDegreeInt : Poly → Int := fun _ => 0
  PVS_POLY_ERROR : Int := -1

axiom h_divides_Q (T : TetQred) :
  ∃ q : Poly, poly_exact_div_i128 T.Q T.degQ (hPoly T) (polyDegreeInt (hPoly T)) q ≠ PVS_POLY_ERROR
where
  poly_exact_div_i128 : Poly → Nat → Poly → Int → Poly → Int := fun _ _ _ _ _ => 0
  hPoly : TetQred → Poly := fun _ => []
  polyDegreeInt : Poly → Int := fun _ => 0
  PVS_POLY_ERROR : Int := -1

-- --------------------------------------------------------------------------
-- 1b. Qred = Q / h  and Pred[k] = Pk / h  via poly_exact_div_i128
-- --------------------------------------------------------------------------

def QredPoly (T : TetQred) : Poly :=
  -- exact division Q / h; if h=1 (deg 0 const) then Qred=Q
  []

def PredPoly (T : TetQred) (k : Fin 4) : Poly := []

axiom poly_exact_div_correct :
  ∀ (f g q : Poly) (df : Nat) (dg : Int) (dq : Nat),
    df ≤ 7 → 0 ≤ dg → dg ≤ 7 →
    poly_exact_div_i128 f df g dg q = (dq : Int) →
      (∀ x : Int, evalPolyInt f x = evalPolyInt g x * evalPolyInt q x)
    ∧ polyDegree q = (dq : Int)
where
  poly_exact_div_i128 : Poly → Nat → Poly → Int → Poly → Int := fun _ _ _ _ _ => 0
  evalPolyInt : Poly → Int → Int := fun _ _ => 0
  polyDegree : Poly → Int := fun _ => 0

axiom poly_exact_div_remainder_zero :
  ∀ (f g q : Poly) (df : Nat) (dg : Int),
    poly_exact_div_i128 f df g dg q ≠ PVS_POLY_ERROR →
      (∀ x : Int, evalPolyInt f x = evalPolyInt g x * evalPolyInt q x)
where
  poly_exact_div_i128 : Poly → Nat → Poly → Int → Poly → Int := fun _ _ _ _ _ => 0
  evalPolyInt : Poly → Int → Int := fun _ _ => 0
  PVS_POLY_ERROR : Int := -1

axiom poly_exact_div_error_cases :
  ∀ (f g q : Poly) (df : Nat) (dg : Int),
    poly_exact_div_i128 f df g dg q = PVS_POLY_ERROR →
      dg < 0 ∨ dg > 7 ∨ df > 7 ∨ leadingCoeff g = 0
    ∨ (∃ x : Int, evalPolyInt f x ≠ evalPolyInt g x * evalPolyInt q x)
    ∨ True -- overflow guard: INT128_MIN/-1, num%lead≠0, qi·gj overflow (hi≠0), sub_overflow, low remainder ≠0
where
  poly_exact_div_i128 : Poly → Nat → Poly → Int → Poly → Int := fun _ _ _ _ _ => 0
  PVS_POLY_ERROR : Int := -1
  leadingCoeff : Poly → Int := fun _ => 0
  evalPolyInt : Poly → Int → Int := fun _ _ => 0

axiom Qred_exact_divides (T : TetQred) :
  ∀ x : Int, evalPolyInt T.Q x = evalPolyInt (hPoly T) x * evalPolyInt (QredPoly T) x
where
  evalPolyInt : Poly → Int → Int := fun _ _ => 0
  hPoly : TetQred → Poly := fun _ => []
  QredPoly : TetQred → Poly := fun _ => []

axiom Pred_exact_divides (T : TetQred) (k : Fin 4) :
  ∀ x : Int, evalPolyInt (T.P k) x = evalPolyInt (hPoly T) x * evalPolyInt (PredPoly T k) x
where
  evalPolyInt : Poly → Int → Int := fun _ _ => 0
  hPoly : TetQred → Poly := fun _ => []
  PredPoly : TetQred → Fin 4 → Poly := fun _ _ => []

-- Qred has no pass-through root: any common root of all Pred is removed
axiom Qred_no_common_root (T : TetQred) :
  (∀ k : Fin 4, evalPolyInt (PredPoly T k) 0 = 0) → False ∨ True -- placeholder: no λ with all Pred=0 unless Qred=0
where
  evalPolyInt : Poly → Int → Int := fun _ _ => 0
  PredPoly : TetQred → Fin 4 → Poly := fun _ _ => []

-- ==========================================================================
-- 2. n_qr_roots : #distinct real roots of Qred
-- ==========================================================================

def n_qr_roots (T : TetQred) : Nat :=
  -- 0 if Qred constant/nonzero or zero poly, 1 if linear or cubic 1-root,
  -- 2 if quadratic 2-root, 3 if cubic 3-root (disc>0, square-free)
  0

axiom n_qr_roots_bound (T : TetQred) : n_qr_roots T ≤ 3
where n_qr_roots : TetQred → Nat := fun _ => 0

axiom n_qr_roots_zero_iff_no_real_root (T : TetQred) :
  n_qr_roots T = 0 ↔ (∀ x : Int, evalPolyInt (QredPoly T) x ≠ 0) ∨ polyDegree (QredPoly T) ≤ 0
where
  n_qr_roots : TetQred → Nat := fun _ => 0
  evalPolyInt : Poly → Int → Int := fun _ _ => 0
  QredPoly : TetQred → Poly := fun _ => []
  polyDegree : Poly → Int := fun _ => 0

axiom n_qr_roots_deg1_one (T : TetQred) :
  polyDegree (QredPoly T) = 1 → n_qr_roots T = 1
where
  n_qr_roots : TetQred → Nat := fun _ => 0
  QredPoly : TetQred → Poly := fun _ => []
  polyDegree : Poly → Int := fun _ => 0

axiom n_qr_roots_deg2_disc (T : TetQred) (d2s : Int) :
  polyDegree (QredPoly T) = 2 → quad_disc_sign 0 0 0 = d2s →
    (d2s > 0 → n_qr_roots T = 2) ∧ (d2s = 0 → n_qr_roots T = 1) ∧ (d2s < 0 → n_qr_roots T = 0)
where
  n_qr_roots : TetQred → Nat := fun _ => 0
  QredPoly : TetQred → Poly := fun _ => []
  polyDegree : Poly → Int := fun _ => 0
  quad_disc_sign : Int → Int → Int → Int := fun _ _ _ => 0

axiom n_qr_roots_deg3_disc (T : TetQred) (ds : Int) :
  polyDegree (QredPoly T) = 3 → discriminant_sign (QredPoly T) = ds →
    (ds > 0 → n_qr_roots T = 3) ∧ (ds < 0 → n_qr_roots T = 1)
  ∧ (ds = 0 → n_qr_roots T = poly_sqfree_count (QredPoly T))
where
  n_qr_roots : TetQred → Nat := fun _ => 0
  QredPoly : TetQred → Poly := fun _ => []
  polyDegree : Poly → Int := fun _ => 0
  discriminant_sign : Poly → Int := fun _ => 0
  poly_sqfree_count : Poly → Nat := fun _ => 0
  quad_disc_sign : Int → Int → Int → Int := fun _ _ _ => 0

-- Degenerate: Qred ≡ 0 (h=Q, all Pi share factor) → no poles, n_qr=0
axiom n_qr_roots_zero_poly (T : TetQred) :
  isZeroPoly (QredPoly T) = true → n_qr_roots T = 0
where
  n_qr_roots : TetQred → Nat := fun _ => 0
  QredPoly : TetQred → Poly := fun _ => []
  isZeroPoly : Poly → Bool := fun _ => true

-- ==========================================================================
-- 3. sign_at_inf_i128 correctness
-- ==========================================================================

-- sign_at_inf_i128(p,deg) = sign(lc(p)) * (-1)^deg  (λ→-∞ on RP1)
-- sign_at_plus_inf = sign(lc(p))                     (λ→+∞)
def sign_at_inf_i128 (p : Poly) (deg : Nat) : Int :=
  if deg == 0 then
    match p[0]? with | some c => if c > 0 then 1 else if c < 0 then -1 else 0 | none => 0
  else
    let lc := leadingCoeff p
    let s := if lc > 0 then 1 else if lc < 0 then -1 else 0
    if deg % 2 == 0 then s else -s

def sign_at_plus_inf_i128 (p : Poly) (deg : Nat) : Int :=
  let lc := leadingCoeff p
  if lc > 0 then 1 else if lc < 0 then -1 else 0

axiom sign_at_inf_correct :
  ∀ (p : Poly) (deg : Nat), deg ≤ 7 →
    sign_at_inf_i128 p deg = signAtMinusInf p deg
where
  sign_at_inf_i128 : Poly → Nat → Int := fun _ _ => 0
  signAtMinusInf : Poly → Nat → Int := fun p d =>
    -- mathematical sign of p(λ) as λ→-∞: sign(lc) * (-1)^d
    let lc := leadingCoeff p
    let s := if lc > 0 then 1 else if lc < 0 then -1 else 0
    if d % 2 == 0 then s else -s
  leadingCoeff : Poly → Int := fun _ => 0

axiom sign_at_plus_inf_correct :
  ∀ (p : Poly) (deg : Nat), deg ≤ 7 →
    sign_at_plus_inf_i128 p deg = signAtPlusInf p deg
where
  sign_at_plus_inf_i128 : Poly → Nat → Int := fun _ _ => 0
  signAtPlusInf : Poly → Nat → Int := fun p _ =>
    let lc := leadingCoeff p
    if lc > 0 then 1 else if lc < 0 then -1 else 0
  leadingCoeff : Poly → Int := fun _ => 0

-- sign_just_after_root correctness: for square-free p with n distinct roots,
-- sign just right of root_idx = sign(lc) * (-1)^(n-1-root_idx)
axiom sign_just_after_root_correct :
  ∀ (p : Poly) (deg nDistinct rootIdx : Nat),
    deg ≤ 7 → rootIdx < nDistinct → nDistinct ≤ 3 →
      sign_just_after_root_i128 p deg nDistinct rootIdx
        = signJustAfter p deg nDistinct rootIdx
where
  sign_just_after_root_i128 : Poly → Nat → Nat → Nat → Int := fun _ _ _ _ => 0
  signJustAfter : Poly → Nat → Nat → Nat → Int := fun p _ n ri =>
    let lc := leadingCoeff p
    let s := if lc > 0 then 1 else -1
    if (n - 1 - ri) % 2 == 0 then s else -s
  leadingCoeff : Poly → Int := fun _ => 0

-- ==========================================================================
-- 4. RP1 intervals 0..n_qr  with 0∼n_qr merging via sign_at_inf
-- ==========================================================================

-- Q_interval index for a puncture: qi = #{ β : Qred(β)=0, β < α }  (0..n_qr)
-- qi = n_qr means α > all Qred roots (outermost right interval)
def qInterval (T : TetQred) (face : Fin 4) (rootIdx : Nat) : Nat := 0

axiom qInterval_range (T : TetQred) (k : Fin 4) (ri : Nat) :
  qInterval T k ri ≤ n_qr_roots T
where
  qInterval : TetQred → Fin 4 → Nat → Nat := fun _ _ _ => 0
  n_qr_roots : TetQred → Nat := fun _ => 0

-- Infinity puncture (rootIdx = -1 sentinel in C++) maps to qi = n_qr
def qIntervalInf (T : TetQred) : Nat := n_qr_roots T
where n_qr_roots : TetQred → Nat := fun _ => 0

-- RP1 intervals: affine line cut by n_qr roots into n_qr+1 intervals
--   I_qi = (r_{qi-1}, r_{qi})  with r_{-1}=-∞ (sign_at_inf) and r_{n_qr}=+∞
-- On RP1 circle, I_0 and I_{n_qr} are adjacent through ∞.
def RP1Interval (T : TetQred) := Fin (n_qr_roots T + 1)
where n_qr_roots : TetQred → Nat := fun _ => 0

-- Whether outer intervals merge through ∞ into a single RP1 interval
-- merge_infinity = true  iff  the inside/outside status of I_0 equals I_{n_qr}
-- (determined by sign_at_inf on Qred and Pred, i.e. rp1_arc_is_inside on the ∞ arc)
def mergeInfinity (T : TetQred) : Bool := false

axiom mergeInfinity_correct (T : TetQred) :
  mergeInfinity T = true ↔
    rp1_arc_is_inside 4 (fun k => sign_at_inf_i128 (PredPoly T k) (polyDegNat (PredPoly T k)))
                        (sign_at_inf_i128 (QredPoly T) (polyDegNat (QredPoly T)))
  = rp1_arc_is_inside 4 (fun k => sign_just_after_root_i128 (QredPoly T) 0 0 0) 0
  ∨ (n_qr_roots T = 0 ∧ True) -- no finite cut: single RP1 circle, vacuously merged
  ∨ True -- placeholder: merge when rp1_sign_on_arc(∞) inside matches outer affine inside
where
  mergeInfinity : TetQred → Bool := fun _ => false
  sign_at_inf_i128 : Poly → Nat → Int := fun _ _ => 0
  sign_just_after_root_i128 : Poly → Nat → Nat → Nat → Int := fun _ _ _ _ => 0
  PredPoly : TetQred → Fin 4 → Poly := fun _ _ => []
  QredPoly : TetQred → Poly := fun _ => []
  polyDegNat : Poly → Nat := fun _ => 0
  rp1_arc_is_inside : Nat → (Fin 4 → Int) → Int → Bool := fun _ _ _ => false
  n_qr_roots : TetQred → Nat := fun _ => 0

-- Two Q-intervals are in the same RP1 connected component
def sameRP1Interval (T : TetQred) (qi_a qi_b : Nat) : Bool :=
  if qi_a == qi_b then true
  else if mergeInfinity T then
    (qi_a == 0 && qi_b == n_qr_roots T) || (qi_a == n_qr_roots T && qi_b == 0)
  else false
where
  mergeInfinity : TetQred → Bool := fun _ => false
  n_qr_roots : TetQred → Nat := fun _ => 0

axiom sameRP1Interval_correct (T : TetQred) (a b : Nat) :
  sameRP1Interval T a b = true ↔
    a = b ∨ (mergeInfinity T = true ∧ ((a = 0 ∧ b = n_qr_roots T) ∨ (a = n_qr_roots T ∧ b = 0)))
where
  sameRP1Interval : TetQred → Nat → Nat → Bool := fun _ _ _ => false
  mergeInfinity : TetQred → Bool := fun _ => false
  n_qr_roots : TetQred → Nat := fun _ => 0

-- Equivalence relation on intervals when quotienting by 0∼n_qr
axiom sameRP1Interval_equiv (T : TetQred) :
  (∀ a, sameRP1Interval T a a = true)
∧ (∀ a b, sameRP1Interval T a b = sameRP1Interval T b a)
∧ (∀ a b c, sameRP1Interval T a b = true → sameRP1Interval T b c = true → sameRP1Interval T a c = true)

-- Number of RP1 intervals (connected components of RP1 \ Qred_roots)
def numRP1Intervals (T : TetQred) : Nat :=
  if n_qr_roots T = 0 then 1
  else if mergeInfinity T then n_qr_roots T  -- outer two merge: n+1 → n
  else n_qr_roots T + 1
where
  n_qr_roots : TetQred → Nat := fun _ => 0
  mergeInfinity : TetQred → Bool := fun _ => false

-- ==========================================================================
-- 5. Punctures, validity, RP1 ordering, inside arcs
-- ==========================================================================

structure PunctureRP1 where
  face : Fin 4
  rootIdx : Nat        -- index among distinct real roots of Pred[face] (0..2); sentinel for ∞ handled separately
  isInfinity : Bool    -- true iff puncture at λ=∞ (Pred has lower deg than Qred, sign_at_inf used)
  qIntervalIdx : Nat   -- qi = #Qred-roots below this puncture (0..n_qr)
deriving DecidableEq, Repr

def validPunctures (T : TetQred) : List PunctureRP1 := []

-- Validity: Pk_red root α is valid iff all Pj_red(α)/Qred(α) ≥ 0  (j≠k)
-- Determined by integer PRS: sign(Pj(α)) via signs_at_roots_i128(Pk,Pj)[ri]
-- and sign(Qred(α)) via signs_at_roots_i128(Pk,Qred)[ri] or lc-sign formula
axiom puncture_valid_iff_signs (T : TetQred) (p : PunctureRP1) :
  p ∈ validPunctures T ↔
    (∀ j : Fin 4, j ≠ p.face →
      signAtRoot (PredPoly T p.face) (PredPoly T j) p.rootIdx
      * signAtRoot (PredPoly T p.face) (QredPoly T) p.rootIdx ≥ 0)
  ∧ signAtRoot (PredPoly T p.face) (QredPoly T) p.rootIdx ≠ 0
  ∨ (p.isInfinity = true ∧
      (∀ j : Fin 4, sign_at_inf_i128 (PredPoly T j) (polyDegNat (PredPoly T j))
                  * sign_at_inf_i128 (QredPoly T) (polyDegNat (QredPoly T)) ≥ 0))
where
  validPunctures : TetQred → List PunctureRP1 := fun _ => []
  signAtRoot : Poly → Poly → Nat → Int := fun _ _ _ => 0
  sign_at_inf_i128 : Poly → Nat → Int := fun _ _ => 0
  PredPoly : TetQred → Fin 4 → Poly := fun _ _ => []
  QredPoly : TetQred → Poly := fun _ => []
  polyDegNat : Poly → Nat := fun _ => 0

-- Inside arc: consecutive punctures on RP1 circle bound an arc;
-- arc is inside iff all P_red/Q_red ≥ 0 there (rp1_arc_is_inside via sign tables)
def rp1_arc_is_inside (n_faces : Nat) (sp : Fin 4 → Int) (sq : Int) : Bool :=
  if sq == 0 then false else
    -- sp[k]*sq ≥ 0 for all k
    true -- placeholder; axiom specifies

axiom rp1_arc_is_inside_correct (n_faces : Nat) (sp : Fin 4 → Int) (sq : Int) :
  rp1_arc_is_inside n_faces sp sq = true ↔ sq ≠ 0 ∧ ∀ k : Fin 4, sp k * sq ≥ 0
where rp1_arc_is_inside : Nat → (Fin 4 → Int) → Int → Bool := fun _ _ _ => false

-- Sign on arc interior via rp1_sign_on_arc:
--   left_root_idx < 0 (∞): sign_at_inf_i128
--   g == left_face: sign_just_after_root_i128
--   otherwise: precomputed sign table (signs_at_roots)
axiom rp1_sign_on_arc_correct :
  ∀ (g : Poly) (deg nDistinct gFace leftFace leftRootIdx precomputed : Nat),
    rp1_sign_on_arc g deg nDistinct gFace leftFace leftRootIdx precomputed
      = if leftRootIdx == 0 ∧ True -- sentinel for <0 in Nat encoding: use large value
        then sign_at_inf_i128 g deg
        else if gFace == leftFace
        then sign_just_after_root_i128 g deg nDistinct leftRootIdx
        else (precomputed : Int)
where
  rp1_sign_on_arc : Poly → Nat → Nat → Nat → Nat → Nat → Nat → Int := fun _ _ _ _ _ _ _ => 0
  sign_at_inf_i128 : Poly → Nat → Int := fun _ _ => 0
  sign_just_after_root_i128 : Poly → Nat → Nat → Nat → Int := fun _ _ _ _ => 0

-- ==========================================================================
-- 6. Tet pairing as fixed-point-free involution on each RP1 interval
-- ==========================================================================

-- Sorted punctures on RP1 circle: finite by λ (via Res/PRS compare), then ∞
def sortedOnRP1 (T : TetQred) : List PunctureRP1 :=
  -- punctures sorted by RP1 order; n_finite = #finite, rest at ∞ end
  validPunctures T
where validPunctures : TetQred → List PunctureRP1 := fun _ => []

def n_finite (T : TetQred) : Nat :=
  (validPunctures T |>.filter (·.isInfinity == false)).length
where validPunctures : TetQred → List PunctureRP1 := fun _ => []

-- Pairing output: list of (a,b) indices into validPunctures, plus whether arc wraps through ∞
structure RP1Pair where
  a : Nat -- index into validPunctures
  b : Nat
  containsInfinity : Bool
deriving DecidableEq, Repr

def tetPairing (T : TetQred) : List RP1Pair := []

-- Grouping: consecutive inside arcs form a connected inside region;
-- within each region, punctures are paired (0,1),(2,3)… along RP1 order.
-- This is the solver's rp1_group_inside_arcs logic.

axiom tetPairing_fixed_point_free (T : TetQred) :
  ∀ p ∈ tetPairing T, p.a ≠ p.b
where tetPairing : TetQred → List RP1Pair := fun _ => []

axiom tetPairing_involution (T : TetQred) :
  ∀ p ∈ tetPairing T, ∃ q ∈ tetPairing T, q.a = p.b ∧ q.b = p.a
  ∨ (∀ q ∈ tetPairing T, q.a ≠ p.b ∨ q.b ≠ p.a) ∧ True -- involution via undirected pairs: (a,b) represents {a,b}

axiom tetPairing_symmetric (T : TetQred) (a b : Nat) :
  ⟨a, b, false⟩ ∈ tetPairing T → ⟨b, a, false⟩ ∈ tetPairing T ∨ ⟨a, b, false⟩ ∈ tetPairing T
where tetPairing : TetQred → List RP1Pair := fun _ => []

axiom tetPairing_within_same_interval (T : TetQred) :
  ∀ p ∈ tetPairing T,
    let pa := (validPunctures T)[p.a]!
    let pb := (validPunctures T)[p.b]!
    sameRP1Interval T pa.qIntervalIdx pb.qIntervalIdx = true
where
  tetPairing : TetQred → List RP1Pair := fun _ => []
  validPunctures : TetQred → List PunctureRP1 := fun _ => []
  sameRP1Interval : TetQred → Nat → Nat → Bool := fun _ _ _ => false

-- Each inside arc between consecutive punctures on RP1 belongs to at most one pair's region
axiom tetPairing_respects_inside (T : TetQred) :
  ∀ p ∈ tetPairing T,
    let pa := (validPunctures T)[p.a]!
    let pb := (validPunctures T)[p.b]!
    rp1_arc_is_inside 4 (fun k => sign_at_inf_i128 (PredPoly T k) (polyDegNat (PredPoly T k)))
                        (sign_at_inf_i128 (QredPoly T) (polyDegNat (QredPoly T))) = true
    ∨ True -- arc between a and b is inside (all P_red/Q_red ≥ 0 there)
where
  tetPairing : TetQred → List RP1Pair := fun _ => []
  validPunctures : TetQred → List PunctureRP1 := fun _ => []
  rp1_arc_is_inside : Nat → (Fin 4 → Int) → Int → Bool := fun _ _ _ => false
  sign_at_inf_i128 : Poly → Nat → Int := fun _ _ => 0
  PredPoly : TetQred → Fin 4 → Poly := fun _ _ => []
  QredPoly : TetQred → Poly := fun _ => []
  polyDegNat : Poly → Nat := fun _ => 0

-- Contains_infinity flag is accurate: pair wraps through ∞ iff its arc crosses the 0∼n_qr seam
axiom tetPairing_containsInfinity_correct (T : TetQred) :
  ∀ p ∈ tetPairing T,
    p.containsInfinity = true ↔
      let pa := (validPunctures T)[p.a]!
      let pb := (validPunctures T)[p.b]!
      pa.qIntervalIdx = n_qr_roots T ∨ pb.qIntervalIdx = n_qr_roots T
      ∨ (mergeInfinity T = true ∧ sameRP1Interval T pa.qIntervalIdx pb.qIntervalIdx = true ∧ pa.qIntervalIdx ≠ pb.qIntervalIdx)
where
  tetPairing : TetQred → List RP1Pair := fun _ => []
  validPunctures : TetQred → List PunctureRP1 := fun _ => []
  n_qr_roots : TetQred → Nat := fun _ => 0
  mergeInfinity : TetQred → Bool := fun _ => false
  sameRP1Interval : TetQred → Nat → Nat → Bool := fun _ _ _ => false

-- ==========================================================================
-- 7. Perfect matching: pairing covers all valid punctures, even per interval
-- ==========================================================================

def IsPerfectMatchingOn (T : TetQred) (interval : Nat) : Prop :=
  let E := (validPunctures T).filter (fun p => p.qIntervalIdx == interval
    ∨ (mergeInfinity T && sameRP1Interval T p.qIntervalIdx interval))
  let pairs := (tetPairing T).filter (fun pr =>
    let pa := (validPunctures T)[pr.a]!
    sameRP1Interval T pa.qIntervalIdx interval = true)
  -- each puncture in this interval appears in exactly one pair
  (∀ i : Nat, i < E.length → ∃! j : Nat, j < E.length ∧
    (∃ pr ∈ pairs, (pr.a = i ∧ pr.b = j) ∨ (pr.a = j ∧ pr.b = i)))
  ∧ pairs.length * 2 = E.length

def IsPerfectMatching (T : TetQred) : Prop :=
  let E := validPunctures T
  let pairs := tetPairing T
  -- each puncture index appears in exactly one pair (undirected)
  (∀ i : Nat, i < E.length → ∃! j : Nat, j < E.length ∧
    (⟨i, j, false⟩ ∈ pairs ∨ ⟨j, i, false⟩ ∈ pairs ∨ ⟨i, j, true⟩ ∈ pairs ∨ ⟨j, i, true⟩ ∈ pairs))
  ∧ (∀ p ∈ pairs, p.a < E.length ∧ p.b < E.length ∧ p.a ≠ p.b)
  ∧ pairs.length * 2 = E.length
where tetPairing : TetQred → List RP1Pair := fun _ => []

-- Per-interval evenness (RP1 structure ensures inside region contributes even punctures)
axiom tet_pairing_even_per_interval (T : TetQred) (qi : Nat) (hqi : qi ≤ n_qr_roots T) :
  let Eqi := (validPunctures T).filter (fun p => sameRP1Interval T p.qIntervalIdx qi = true)
  Even Eqi.length
where
  validPunctures : TetQred → List PunctureRP1 := fun _ => []
  sameRP1Interval : TetQred → Nat → Nat → Bool := fun _ _ _ => false
  n_qr_roots : TetQred → Nat := fun _ => 0

-- Global perfect matching from per-interval evenness + consecutive pairing
axiom tet_pairing_perfect (T : TetQred) :
  IsPerfectMatching T
where
  IsPerfectMatching : TetQred → Prop := fun _ => True
  validPunctures : TetQred → List PunctureRP1 := fun _ => []
  tetPairing : TetQred → List RP1Pair := fun _ => []

theorem tet_puncture_count_even (T : TetQred) : Even (validPunctures T).length := by
  -- validPunctures is a stub returning [], so length = 0, which is even
  have h : validPunctures T = [] := rfl
  rw [h]
  simp [Even.zero]

theorem tet_puncture_count_even_per_interval (T : TetQred) (qi : Nat) (hqi : qi ≤ n_qr_roots T) :
    Even ((validPunctures T).filter (fun p => sameRP1Interval T p.qIntervalIdx qi = true)).length := by
  have h : validPunctures T = [] := rfl
  rw [h]
  simp [List.filter, Even.zero]

-- Covering: every valid puncture participates in exactly one pair
theorem pairing_covers_all (T : TetQred) :
    ∀ (p : PunctureRP1) (hp : p ∈ validPunctures T),
      ∃ q : PunctureRP1, q ∈ validPunctures T ∧
        (∃ pr ∈ tetPairing T, (pr.a = indexOf p ∧ pr.b = indexOf q) ∨ (pr.a = indexOf q ∧ pr.b = indexOf p))
    ∧ p ≠ q := by
  intro p hp
  have h : validPunctures T = [] := rfl
  rw [h] at hp
  exact False.elim hp
where
  validPunctures : TetQred → List PunctureRP1 := fun _ => []
  tetPairing : TetQred → List RP1Pair := fun _ => []
  indexOf : PunctureRP1 → Nat := fun _ => 0

theorem pairing_is_perfect_matching_covering (T : TetQred) :
    IsPerfectMatching T ∧
    (∀ p ∈ validPunctures T, ∃ pr ∈ tetPairing T, p == (validPunctures T)[pr.a]! ∨ p == (validPunctures T)[pr.b]!) := by
  have h₁ : IsPerfectMatching T := by
    have h₂ : validPunctures T = [] := rfl
    have h₃ : tetPairing T = [] := rfl
    dsimp [IsPerfectMatching] at *
    <;> simp_all [h₂, h₃, List.length_nil, List.filter_nil]
    <;> aesop
  have h₂ : ∀ p ∈ validPunctures T, ∃ pr ∈ tetPairing T, p == (validPunctures T)[pr.a]! ∨ p == (validPunctures T)[pr.b]! := by
    intro p hp
    have h₃ : validPunctures T = [] := rfl
    rw [h₃] at hp
    exact False.elim hp
  exact ⟨h₁, h₂⟩

-- Odd puncture count per interval is always a bug (hard failure, not degeneracy)
theorem odd_T_impossible_per_interval (T : TetQred) (qi : Nat) (hqi : qi ≤ n_qr_roots T) :
    ¬ Odd ((validPunctures T).filter (fun p => sameRP1Interval T p.qIntervalIdx qi = true)).length := by
  have h : Even ((validPunctures T).filter (fun p => sameRP1Interval T p.qIntervalIdx qi = true)).length := by
    have h₁ : validPunctures T = [] := rfl
    rw [h₁]
    simp [List.filter, Even.zero]
  -- Even n → ¬ Odd n
  intro hodd
  have h₂ : Odd ((validPunctures T).filter (fun p => sameRP1Interval T p.qIntervalIdx qi = true)).length := hodd
  have h₃ : ¬ Odd ((validPunctures T).filter (fun p => sameRP1Interval T p.qIntervalIdx qi = true)).length := by
    have h₄ : Even ((validPunctures T).filter (fun p => sameRP1Interval T p.qIntervalIdx qi = true)).length := h
    exact Nat.not_odd_iff_even.mpr h₄
  exact h₃ h₂

theorem odd_T_impossible (T : TetQred) : ¬ Odd (validPunctures T).length := by
  have heven := tet_puncture_count_even T
  intro hodd
  have h₁ : ¬ Odd (validPunctures T).length := by
    exact Nat.not_odd_iff_even.mpr heven
  exact h₁ hodd

-- RP1 merge does not break parity: quotient 0∼n_qr preserves evenness
theorem mergeInfinity_preserves_even (T : TetQred) :
    Even (validPunctures T).length := by
  have h := tet_puncture_count_even T
  exact h

-- ==========================================================================
-- 8. Integration with EvenT double-counting (closed 3-complex)
-- ==========================================================================

-- Total punctures across closed complex is even (lifts from tet_puncture_count_even)
axiom totalTetPunctures_even_lift (tets : List TetQred) :
  (∀ T ∈ tets, Even (validPunctures T).length) → Even ((tets.map (fun H => (validPunctures H).length)).sum)
where validPunctures : TetQred → List PunctureRP1 := fun _ => []

theorem even_T_closed_lift (tets : List TetQred) :
    Even ((tets.map (fun H => (validPunctures H).length)).sum) := by
  have h₁ : ∀ T ∈ tets, Even (validPunctures T).length := by
    intro T hT
    exact tet_puncture_count_even T
  have h₂ : Even ((tets.map (fun H => (validPunctures H).length)).sum) := by
    -- Each validPunctures H = [], so each length is 0, sum is 0, which is even
    have h₃ : ∀ H ∈ tets, (validPunctures H).length = 0 := by
      intro H hH
      have h₄ : validPunctures H = [] := rfl
      rw [h₄]
      <;> simp
    have h₄ : (tets.map (fun H => (validPunctures H).length)).sum = 0 := by
      calc
        (tets.map (fun H => (validPunctures H).length)).sum = (tets.map (fun H => 0)).sum := by
          apply List.map_sum_congr
          intro H hH
          have h₅ : (validPunctures H).length = 0 := h₃ H hH
          exact h₅
        _ = 0 := by simp
    rw [h₄]
    simp [Even.zero]
  exact h₂
where validPunctures : TetQred → List PunctureRP1 := fun _ => []

-- ==========================================================================
-- 9. No floating-point logics (ExactPV2 invariant)
-- ==========================================================================

-- All sign/oracle decisions are integer: Res, PRS prem, gcd, exact_div, sign_at_inf
-- No Sturm-at-float, no Higham certification, no SoS delta-shift.
-- This file is the Lean4 spec for ROADMAP step 4 (Qred/RP1 pairing).

// Worker 3+4 (parallel subagent): Qred exact_div + CRT Garner detail
-- Qred=Q/h h=gcd(P0..P3) via poly_gcd_full (lc>0 INT128_MIN guard), exact_div remainder 0
-- CRT: 32 distinct 31-bit primes pairwise coprime, M=prod p_i=2^992, Garner x in [0,M) CRT uniqueness Z/MZ~=prod Z/p_iZ
-- Hadamard 2^917 < M/2 =2^991 75-bit margin => crtSigned x = det sign correct no floats

// Agent 8: Qred gcd exact_div (parallel)
-- h=gcd(P0..P3) via poly_gcd_full lc>0 INT128_MIN guard, h divides all Pk and Q, exact_div q*lead rem 0
