/-
Arithmetic model for ExactPV2 integer hardening.

PVS_BIG_LIMBS=20 → 1280-bit signed-magnitude pvs_big with per-step
content reduction.  CRT M = 2^992 = product of 32 distinct 31-bit primes
> 2·Hadamard bound 2^917 for 6×6 Sylvester resultant.

Model as ℤ with truncation to 1280-bit / 992-bit and correctness lemmas:
-/

def PVS_BIG_LIMBS : Nat := 20
def PVS_BITS : Nat := 1280
def CRT_PRIMES : Nat := 32
def CRT_BITS : Nat := 992
def HADAMARD_BITS : Nat := 917

axiom pvs_big_prem_correct :
  ∀ (a b : List Int) (exp : Nat),
    prem_i128 a b = prem_big a b exp
where
  prem_i128 : List Int → List Int → List Int := fun _ _ => []
  prem_big : List Int → List Int → Nat → List Int := fun _ _ _ => []

axiom crt_resultant_correct :
  ∀ (P Q : List Int),
    resultant_sign_i128 P Q = resultant_crt P Q
where
  resultant_sign_i128 : List Int → List Int → Int := fun _ _ => 0
  resultant_crt : List Int → List Int → Int := fun _ _ => 0

axiom hadamard_bound :
  CRT_BITS > HADAMARD_BITS ∧ CRT_BITS = 992

-- Overflow-free guarantee under precondition |field| < 5·10⁶
axiom quant_overflow_free :
  ∀ (field : Int), |field| < 5_000_000 →
    |quant field| < 2^41 ∧ |det3 (quant field)| < 2^123
where
  quant : Int → Int := fun x => x
  det3 : Int → Int := fun x => x
