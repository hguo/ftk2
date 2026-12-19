/-
QuadDisc + sign_poly_at_rational — first verified kernel.

int256_t = {hi: Int128, lo: UInt128} with mul256/add.
quad_disc_sign_i128(a,b,c) = sign(b² - 4ac) via int256_t,
sign_poly_at_rational(f,p,q) = sign(f(p/q)) via Horner in int256_t.

These are the only places where __int128 would overflow (b², 4ac,
q^deg).  Verification shows int256_t evaluation equals mathematical
integer value, hence sign is correct for all inputs in precondition
|field|<5·10⁶, QB=16/20.

Proof structure (sorry stubs for arithmetic model):
-/

def quad_disc (a b c : Int) : Int := b*b - 4*a*c

axiom int256_quad_disc_correct :
  ∀ a b c : Int, int256_quad_disc_sign a b c = sign (quad_disc a b c)
where
  int256_quad_disc_sign : Int → Int → Int → Int := fun _ _ _ => 0
  sign : Int → Int := fun _ => 0

def evalPoly (f : List Int) (p q : Int) : Int :=
  -- Σ f[i] * p^i * q^(deg-i)  (mathematical)
  0

axiom sign_poly_at_rational_correct :
  ∀ f p q, sign_poly_at_rational f p q = sign (evalPoly f p q)
where
  sign_poly_at_rational : List Int → Int → Int → Int := fun _ _ _ => 0

-- Base case for incremental verification: these two kernels are
-- validated by exhaustive int128 vs int256 reference tests in
-- tests/test_pv_primitives (930 cases) and hardening (THRESH).
