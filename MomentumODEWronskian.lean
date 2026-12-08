prelude
import Init.Omega
import Init.Grind

/-!
# Momentum-Space Differential Operators for Hyperbolic-Kinetic Quantum Mechanics:
  Parity-Factored Wronskians, Symplectic Invariants, Gauge-Invariant Commutation
  Criteria, Zero-Tunneling Algebra, SU(4) Toda Symmetries, and 4N Chebyshev Laws

Standalone zero-Mathlib Lean 4 formalization (`lean -DwarningAsError=true` and
`leanchecker --fresh`), with zero `sorry`, zero custom `axiom`, zero `native_decide`,
and zero `@[extern]`.

Scope: This file formally verifies the finite-dimensional polynomial, matrix, and
symbolic-ring algebraic identities underlying the paper over `Int` and `CInt = Z[i]`
(which transfer directly to `R` and `C` for polynomial identities). Analytic ODE
asymptotics, continuous WKB/trigonometric integrals, Hilbert-space spectral theory,
and numerical shooting are proved analytically or checked numerically in `verify_paper.py`.

Six certified algebraic sectors (20 main theorems):
  1. `N = 2` parity Wronskian factorization and elementary jet non-vanishing.
  2. `N = 4` parity Wronskian factorization, genuine Lagrangian simultaneous-vanishing
     witness (`omega_4 = 0`), full 6-component compound-matrix flow & Lagrange invariant
     conservation derived directly from the 4th-order ODE, and even-odd symplectic duality.
  3. `N = 6` recursive-cofactor parity Wronskian factorization, genuine Lagrangian
     `2 even + 1 odd` witness (`omega_6 = 0`, all `2 x 2` minors of `M_o` zero),
     full projector equivalence `P_6 (U U^T) P_6 = U U^T <-> B = M_e M_o^T = 0` with
     `O(3)` / scaled-orthogonal gauge invariance and orthonormal converse, and
     `omega_6` skew-symmetry, parity anti-invariance, and ODE conservation.
  4. `N = 8` Lagrange bilinear concomitant `J_8` skew-symmetry, parity anti-invariance,
     and 8th-order ODE conservation, plus `8 x 8` projector commutation equivalence,
     `O(4)` / scaled-orthogonal gauge invariance, and genuine Lagrangian `2 even + 2 odd`
     4-fold degeneracy witness in `LGr(4, 8)`.
  5. Exact `*-ring` zero-tunneling localization skeletons over `CInt = Z[i]` for `N = 4`,
     `N = 6`, and `N = 8` and phase-cancellation time invariance.
  6. Pairwise-distinct decaying root counts (`N = 2, 4, 6`), universal absence of purely
     imaginary roots for all even `N = 2m` alongside universal existence of the purely
     imaginary oscillatory root `omega = +i` for all odd `N = 2m + 1`, `SU(4)` Toda Lax
     spectral curve and exact `H_2/H_3` Jacobi symmetries, and universal `4N` Chebyshev
     polynomial factorizations & symbolic radical-elimination laws (`N = 4, 6, 8`).
-/

namespace MomentumODEWronskian

/-! ## Section 1: Exact 2nd-Order Parity Wronskian and Jet Non-Vanishing (`N = 2`) -/

/-- Exact `2 x 2` determinant over `Int` with columns `(a0, a1)` and `(b0, b1)`. -/
def det2 (a0 b0 a1 b1 : Int) : Int :=
  a0 * b1 - b0 * a1

/-- `2`-component jet `(psi(0), psi'(0))` for a 2nd-order ODE. -/
structure Vec2 where
  x0 : Int
  x1 : Int
  deriving DecidableEq

/-- Parity reflection `P_2(psi(0), psi'(0)) = (psi(0), -psi'(0))`. -/
def P2 (v : Vec2) : Vec2 :=
  ⟨v.x0, -v.x1⟩

/-- Theorem 1: For a 2nd-order ODE (`N = 2`), the `2 x 2` parity matching Wronskian
    of any jet `v = (psi(0), psi'(0))` and its parity reflection `P_2 v` factors
    identically as `det2 [v, P_2 v] = -2 * psi(0) * psi'(0)`. -/
theorem sturm_liouville_n2_parity_wronskian (v : Vec2) :
    det2 v.x0 (P2 v).x0 v.x1 (P2 v).x1 = -2 * v.x0 * v.x1 := by
  cases v with | mk x0 x1 =>
  simp only [det2, P2]
  grind

/-- Theorem 2: Elementary 2nd-order jet non-vanishing and Wronskian factor lemma (`N = 2`).
    For any nonzero jet `v != (0, 0)`, the odd boundary condition `v.x0 = 0` and even
    boundary condition `v.x1 = 0` cannot vanish simultaneously, and the matching Wronskian
    vanishes iff `v.x0 = 0` or `v.x1 = 0`. (Combined with analytic ODE IVP uniqueness in
    the main text, this forbids parity degeneracy at `N = 2`.) -/
theorem sturm_liouville_n2_no_simultaneous_parity_degeneracy (v : Vec2) (hne : v ≠ ⟨0, 0⟩) :
    ¬ (v.x0 = 0 ∧ v.x1 = 0) ∧
    (det2 v.x0 (P2 v).x0 v.x1 (P2 v).x1 = 0 ↔ v.x0 = 0 ∨ v.x1 = 0) := by
  constructor
  · intro ⟨h0, h1⟩
    apply hne
    cases v with | mk x0 x1 =>
    simp only at h0 h1
    subst h0
    subst h1
    rfl
  · rw [sturm_liouville_n2_parity_wronskian]
    constructor
    · intro h
      have hmul : v.x0 * v.x1 = 0 := by grind
      exact Int.mul_eq_zero.mp hmul
    · intro h
      rcases h with h0 | h1
      · rw [h0]; simp
      · rw [h1]; simp

/-! ## Section 2: Exact 4th-Order Parity Wronskian, Lagrangian Witness, and Compound Flow (`N = 4`) -/

/-- `4`-component jet `(psi, psi', psi'', psi''')` for a 4th-order ODE. -/
structure Vec4 where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int
  deriving DecidableEq

/-- Parity reflection `P_4(x0, x1, x2, x3) = (x0, -x1, x2, -x3)`. -/
def P4 (v : Vec4) : Vec4 :=
  ⟨v.x0, -v.x1, v.x2, -v.x3⟩

/-- Negation in `Vec4`. -/
def neg4 (v : Vec4) : Vec4 :=
  ⟨-v.x0, -v.x1, -v.x2, -v.x3⟩

/-- Linear combination `a * v + b * w` in `Vec4`. -/
def linComb4 (a b : Int) (v w : Vec4) : Vec4 :=
  ⟨a * v.x0 + b * w.x0, a * v.x1 + b * w.x1, a * v.x2 + b * w.x2, a * v.x3 + b * w.x3⟩

/-- Exact `3 x 3` determinant over `Int` (row-0 cofactor expansion). -/
def det3 (a00 a01 a02 a10 a11 a12 a20 a21 a22 : Int) : Int :=
  a00 * det2 a11 a12 a21 a22 - a01 * det2 a10 a12 a20 a22 + a02 * det2 a10 a11 a20 a21

/-- Exact `4 x 4` determinant of four column vectors `[c0, c1, c2, c3]` (row-0 cofactor expansion). -/
def det4 (c0 c1 c2 c3 : Vec4) : Int :=
  c0.x0 * det3 c1.x1 c2.x1 c3.x1 c1.x2 c2.x2 c3.x2 c1.x3 c2.x3 c3.x3
  - c1.x0 * det3 c0.x1 c2.x1 c3.x1 c0.x2 c2.x2 c3.x2 c0.x3 c2.x3 c3.x3
  + c2.x0 * det3 c0.x1 c1.x1 c3.x1 c0.x2 c1.x2 c3.x2 c0.x3 c1.x3 c3.x3
  - c3.x0 * det3 c0.x1 c1.x1 c2.x1 c0.x2 c1.x2 c2.x2 c0.x3 c1.x3 c2.x3

/-- Odd-parity `2 x 2` Wronskian determinant `D_-(v, w) = det [[v0, w0], [v2, w2]]`. -/
def Dminus4 (v w : Vec4) : Int :=
  det2 v.x0 w.x0 v.x2 w.x2

/-- Even-parity `2 x 2` Wronskian determinant `D_+(v, w) = det [[v1, w1], [v3, w3]]`. -/
def Dplus4 (v w : Vec4) : Int :=
  det2 v.x1 w.x1 v.x3 w.x3

/-- Canonical symplectic pairing `omega_4(u, v)` of the self-adjoint 4th-order ODE
    `psi'''' + alpha psi'' + q psi = 0`. -/
def omega4 (alpha : Int) (u v : Vec4) : Int :=
  (u.x0 * v.x3 - u.x3 * v.x0) - (u.x1 * v.x2 - u.x2 * v.x1) + alpha * (u.x0 * v.x1 - u.x1 * v.x0)

/-- Companion-matrix derivative `v'` along the 4th-order ODE `psi'''' + alpha psi'' + q psi = 0`. -/
def ode4Deriv (alpha q : Int) (v : Vec4) : Vec4 :=
  ⟨v.x1, v.x2, v.x3, -alpha * v.x2 - q * v.x0⟩

/-- Theorem 3: Exact 4th-order parity Wronskian block factorization (`N = 4`).
    For any two 4-component jets `v, w`, the `4 x 4` global matching Wronskian
    `det [v, w, P_4 v, P_4 w]` factors identically as `-4 * D_-(v, w) * D_+(v, w)`. -/
theorem wronskian4_parity_factorization (v w : Vec4) :
    det4 v w (P4 v) (P4 w) = -4 * Dminus4 v w * Dplus4 v w := by
  cases v with | mk v0 v1 v2 v3 =>
  cases w with | mk w0 w1 w2 w3 =>
  simp only [det4, det3, det2, P4, Dminus4, Dplus4]
  grind

/-- Theorem 4: Genuine Lagrangian 2-fold simultaneous parity-degeneracy witness at `N = 4`.
    For arbitrary parameter `alpha`, `v = (1, 0, 0, 0)` (even) and `w = (0, 1, 0, -alpha)` (odd)
    are linearly independent, satisfy `P_4 v = v` and `P_4 w = -w`, make both `D_-(v, w) = 0`
    and `D_+(v, w) = 0`, and span a genuine Lagrangian 2-plane in `LGr(2, 4)` (`omega_4 = 0`
    identically on all pairs). -/
theorem wronskian4_simultaneous_parity_degeneracy_witness (alpha : Int) :
    let v : Vec4 := ⟨1, 0, 0, 0⟩
    let w : Vec4 := ⟨0, 1, 0, -alpha⟩
    (∀ a b : Int, linComb4 a b v w = ⟨0, 0, 0, 0⟩ → a = 0 ∧ b = 0) ∧
    Dminus4 v w = 0 ∧ Dplus4 v w = 0 ∧
    P4 v = v ∧ P4 w = neg4 w ∧
    omega4 alpha v v = 0 ∧ omega4 alpha w w = 0 ∧ omega4 alpha v w = 0 := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro a b h
    simp only [linComb4] at h
    injection h with h0 h1 _ _
    omega
  · simp only [Dminus4, det2]; omega
  · simp only [Dplus4, det2]; omega
  · simp only [P4]; rfl
  · simp only [P4, neg4]; grind
  · simp only [omega4]; grind
  · simp only [omega4]; grind
  · simp only [omega4]; grind

/-- Theorem 5: Exact `Lambda^2(C^4)` compound-matrix flow `Z' = A^(2) Z` and Lagrange
    symplectic conservation derived directly from the 4th-order ODE `psi'''' + alpha psi'' + q psi = 0`.
    For arbitrary solution jets `v, w`, computing `dv = ode4Deriv alpha q v`, `dw = ode4Deriv alpha q w`,
    the six Plucker coordinates `z_ij = v_i w_j - v_j w_i`, and their exact Leibniz derivatives
    `dz_ij = dv_i w_j + v_i dw_j - dv_j w_i - v_j dw_i` reproduces all six equations of `Z' = A^(2) Z`
    and proves `d/dp (z03 - z12 + alpha * z01) = 0` identically. -/
theorem n4_plucker_lagrangian_conservation (alpha q : Int) (v w : Vec4) :
    let dv := ode4Deriv alpha q v
    let dw := ode4Deriv alpha q w
    let z01 := v.x0 * w.x1 - v.x1 * w.x0
    let z02 := v.x0 * w.x2 - v.x2 * w.x0
    let z03 := v.x0 * w.x3 - v.x3 * w.x0
    let z12 := v.x1 * w.x2 - v.x2 * w.x1
    let z13 := v.x1 * w.x3 - v.x3 * w.x1
    let z23 := v.x2 * w.x3 - v.x3 * w.x2
    let dz01 := dv.x0 * w.x1 + v.x0 * dw.x1 - dv.x1 * w.x0 - v.x1 * dw.x0
    let dz02 := dv.x0 * w.x2 + v.x0 * dw.x2 - dv.x2 * w.x0 - v.x2 * dw.x0
    let dz03 := dv.x0 * w.x3 + v.x0 * dw.x3 - dv.x3 * w.x0 - v.x3 * dw.x0
    let dz12 := dv.x1 * w.x2 + v.x1 * dw.x2 - dv.x2 * w.x1 - v.x2 * dw.x1
    let dz13 := dv.x1 * w.x3 + v.x1 * dw.x3 - dv.x3 * w.x1 - v.x3 * dw.x1
    let dz23 := dv.x2 * w.x3 + v.x2 * dw.x3 - dv.x3 * w.x2 - v.x3 * dw.x2
    dz01 = z02 ∧
    dz02 = z12 + z03 ∧
    dz03 = z13 - alpha * z02 ∧
    dz12 = z13 ∧
    dz13 = z23 + q * z01 - alpha * z12 ∧
    dz23 = q * z02 ∧
    dz03 - dz12 + alpha * dz01 = 0 := by
  cases v; cases w
  simp only [ode4Deriv]
  refine ⟨by grind, by grind, by grind, by grind, by grind, by grind, by grind⟩

/-- Theorem 6: `omega_4` is skew-symmetric, parity-anti-invariant (`omega_4(P u, P v) = -omega_4(u, v)`),
    and couples an even vector `(v0, 0, v2, 0)` to its symplectic-orthogonal odd partner
    `(0, w1, 0, w3)` via `v0 * w3 + v2 * w1 + alpha * v0 * w1 = 0`. -/
theorem n4_lagrangian_even_odd_duality (alpha : Int) (u v : Vec4) (v0 v2 w1 w3 : Int) :
    omega4 alpha u v = -omega4 alpha v u ∧
    omega4 alpha (P4 u) (P4 v) = -omega4 alpha u v ∧
    omega4 alpha ⟨v0, 0, v2, 0⟩ ⟨0, w1, 0, w3⟩ = v0 * w3 + v2 * w1 + alpha * v0 * w1 := by
  cases u with | mk u0 u1 u2 u3 =>
  cases v with | mk x0 x1 x2 x3 =>
  simp only [omega4, P4]
  refine ⟨by grind, by grind, by grind⟩

/-! ## Section 3: Exact 6th-Order Recursive-Cofactor Wronskian, Projector Criterion, and Symplectic Form (`N = 6`) -/

/-- `6`-component jet `(psi, psi', ..., psi^(5))` for a 6th-order ODE. -/
structure Vec6 where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int
  x4 : Int
  x5 : Int
  deriving DecidableEq

/-- Parity reflection `P_6(x0, x1, x2, x3, x4, x5) = (x0, -x1, x2, -x3, x4, -x5)`. -/
def P6 (v : Vec6) : Vec6 :=
  ⟨v.x0, -v.x1, v.x2, -v.x3, v.x4, -v.x5⟩

/-- Negation in `Vec6`. -/
def neg6 (v : Vec6) : Vec6 :=
  ⟨-v.x0, -v.x1, -v.x2, -v.x3, -v.x4, -v.x5⟩

/-- Coordinate accessor `v_r` for `r : Fin 6`. -/
def vec6At (v : Vec6) (r : Fin 6) : Int :=
  match r.val with
  | 0 => v.x0
  | 1 => v.x1
  | 2 => v.x2
  | 3 => v.x3
  | 4 => v.x4
  | _ => v.x5

/-- Parity sign `(-1)^r` for `r : Fin 6`. -/
def paritySign6 (r : Fin 6) : Int :=
  if r.val % 2 = 0 then 1 else -1

/-- Vector subtraction in `Vec6`. -/
def subVec6 (a b : Vec6) : Vec6 :=
  ⟨a.x0 - b.x0, a.x1 - b.x1, a.x2 - b.x2, a.x3 - b.x3, a.x4 - b.x4, a.x5 - b.x5⟩

/-- Linear combination `a * u + b * v + c * w` in `Vec6`. -/
def linComb6 (a b c : Int) (u v w : Vec6) : Vec6 :=
  ⟨a * u.x0 + b * v.x0 + c * w.x0,
   a * u.x1 + b * v.x1 + c * w.x1,
   a * u.x2 + b * v.x2 + c * w.x2,
   a * u.x3 + b * v.x3 + c * w.x3,
   a * u.x4 + b * v.x4 + c * w.x4,
   a * u.x5 + b * v.x5 + c * w.x5⟩

/-- Dot product in `Vec6`. -/
def dot6 (u v : Vec6) : Int :=
  u.x0 * v.x0 + u.x1 * v.x1 + u.x2 * v.x2 + u.x3 * v.x3 + u.x4 * v.x4 + u.x5 * v.x5

/-- Exact `5`-component vector used in recursive cofactor expansion of `det6`. -/
structure Vec5 where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int
  x4 : Int

/-- Exact `5 x 5` determinant via row-0 cofactor expansion into `det4`. -/
def det5 (c0 c1 c2 c3 c4 : Vec5) : Int :=
  c0.x0 * det4 ⟨c1.x1, c1.x2, c1.x3, c1.x4⟩ ⟨c2.x1, c2.x2, c2.x3, c2.x4⟩ ⟨c3.x1, c3.x2, c3.x3, c3.x4⟩ ⟨c4.x1, c4.x2, c4.x3, c4.x4⟩
  - c1.x0 * det4 ⟨c0.x1, c0.x2, c0.x3, c0.x4⟩ ⟨c2.x1, c2.x2, c2.x3, c2.x4⟩ ⟨c3.x1, c3.x2, c3.x3, c3.x4⟩ ⟨c4.x1, c4.x2, c4.x3, c4.x4⟩
  + c2.x0 * det4 ⟨c0.x1, c0.x2, c0.x3, c0.x4⟩ ⟨c1.x1, c1.x2, c1.x3, c1.x4⟩ ⟨c3.x1, c3.x2, c3.x3, c3.x4⟩ ⟨c4.x1, c4.x2, c4.x3, c4.x4⟩
  - c3.x0 * det4 ⟨c0.x1, c0.x2, c0.x3, c0.x4⟩ ⟨c1.x1, c1.x2, c1.x3, c1.x4⟩ ⟨c2.x1, c2.x2, c2.x3, c2.x4⟩ ⟨c4.x1, c4.x2, c4.x3, c4.x4⟩
  + c4.x0 * det4 ⟨c0.x1, c0.x2, c0.x3, c0.x4⟩ ⟨c1.x1, c1.x2, c1.x3, c1.x4⟩ ⟨c2.x1, c2.x2, c2.x3, c2.x4⟩ ⟨c3.x1, c3.x2, c3.x3, c3.x4⟩

/-- Exact `6 x 6` determinant of six column vectors via recursive row-0 cofactor expansion. -/
def det6 (c0 c1 c2 c3 c4 c5 : Vec6) : Int :=
  c0.x0 * det5 ⟨c1.x1, c1.x2, c1.x3, c1.x4, c1.x5⟩ ⟨c2.x1, c2.x2, c2.x3, c2.x4, c2.x5⟩ ⟨c3.x1, c3.x2, c3.x3, c3.x4, c3.x5⟩ ⟨c4.x1, c4.x2, c4.x3, c4.x4, c4.x5⟩ ⟨c5.x1, c5.x2, c5.x3, c5.x4, c5.x5⟩
  - c1.x0 * det5 ⟨c0.x1, c0.x2, c0.x3, c0.x4, c0.x5⟩ ⟨c2.x1, c2.x2, c2.x3, c2.x4, c2.x5⟩ ⟨c3.x1, c3.x2, c3.x3, c3.x4, c3.x5⟩ ⟨c4.x1, c4.x2, c4.x3, c4.x4, c4.x5⟩ ⟨c5.x1, c5.x2, c5.x3, c5.x4, c5.x5⟩
  + c2.x0 * det5 ⟨c0.x1, c0.x2, c0.x3, c0.x4, c0.x5⟩ ⟨c1.x1, c1.x2, c1.x3, c1.x4, c1.x5⟩ ⟨c3.x1, c3.x2, c3.x3, c3.x4, c3.x5⟩ ⟨c4.x1, c4.x2, c4.x3, c4.x4, c4.x5⟩ ⟨c5.x1, c5.x2, c5.x3, c5.x4, c5.x5⟩
  - c3.x0 * det5 ⟨c0.x1, c0.x2, c0.x3, c0.x4, c0.x5⟩ ⟨c1.x1, c1.x2, c1.x3, c1.x4, c1.x5⟩ ⟨c2.x1, c2.x2, c2.x3, c2.x4, c2.x5⟩ ⟨c4.x1, c4.x2, c4.x3, c4.x4, c4.x5⟩ ⟨c5.x1, c5.x2, c5.x3, c5.x4, c5.x5⟩
  + c4.x0 * det5 ⟨c0.x1, c0.x2, c0.x3, c0.x4, c0.x5⟩ ⟨c1.x1, c1.x2, c1.x3, c1.x4, c1.x5⟩ ⟨c2.x1, c2.x2, c2.x3, c2.x4, c2.x5⟩ ⟨c3.x1, c3.x2, c3.x3, c3.x4, c3.x5⟩ ⟨c5.x1, c5.x2, c5.x3, c5.x4, c5.x5⟩
  - c5.x0 * det5 ⟨c0.x1, c0.x2, c0.x3, c0.x4, c0.x5⟩ ⟨c1.x1, c1.x2, c1.x3, c1.x4, c1.x5⟩ ⟨c2.x1, c2.x2, c2.x3, c2.x4, c2.x5⟩ ⟨c3.x1, c3.x2, c3.x3, c3.x4, c3.x5⟩ ⟨c4.x1, c4.x2, c4.x3, c4.x4, c4.x5⟩

/-- Odd-parity `3 x 3` Wronskian determinant `D_-(u, v, w)` (rows `0, 2, 4`). -/
def Dminus6 (u v w : Vec6) : Int :=
  det3 u.x0 v.x0 w.x0 u.x2 v.x2 w.x2 u.x4 v.x4 w.x4

/-- Even-parity `3 x 3` Wronskian determinant `D_+(u, v, w)` (rows `1, 3, 5`). -/
def Dplus6 (u v w : Vec6) : Int :=
  det3 u.x1 v.x1 w.x1 u.x3 v.x3 w.x3 u.x5 v.x5 w.x5

/-- Canonical symplectic pairing `omega_6(x, y)` of the self-adjoint 6th-order ODE
    `psi^(6) + u4 psi^(4) + u2 psi'' - q psi = 0`. -/
def omega6 (u4 u2 : Int) (x y : Vec6) : Int :=
  (-(x.x0 * y.x5 - x.x5 * y.x0)
   + (x.x1 * y.x4 - x.x4 * y.x1)
   - (x.x2 * y.x3 - x.x3 * y.x2))
  + u4 * (-(x.x0 * y.x3 - x.x3 * y.x0) + (x.x1 * y.x2 - x.x2 * y.x1))
  + u2 * (-(x.x0 * y.x1 - x.x1 * y.x0))

/-- Companion-matrix derivative `x'` along `psi^(6) + u4 psi^(4) + u2 psi'' - q psi = 0`. -/
def ode6Deriv (u4 u2 q : Int) (x : Vec6) : Vec6 :=
  ⟨x.x1, x.x2, x.x3, x.x4, x.x5, q * x.x0 - u2 * x.x2 - u4 * x.x4⟩

/- Elementary column-subtraction invariance lemmas for `det4`, `det5`, `det6`. -/
private def subVec4 (a b : Vec4) : Vec4 :=
  ⟨a.x0 - b.x0, a.x1 - b.x1, a.x2 - b.x2, a.x3 - b.x3⟩

private def subVec5 (a b : Vec5) : Vec5 :=
  ⟨a.x0 - b.x0, a.x1 - b.x1, a.x2 - b.x2, a.x3 - b.x3, a.x4 - b.x4⟩

private theorem det4_sub_col3_of_0 (a b c d : Vec4) :
    det4 a b c (subVec4 d a) = det4 a b c d := by
  cases a; cases b; cases c; cases d; simp only [det4, det3, det2, subVec4]; grind

private theorem det4_sub_col3_of_1 (a b c d : Vec4) :
    det4 a b c (subVec4 d b) = det4 a b c d := by
  cases a; cases b; cases c; cases d; simp only [det4, det3, det2, subVec4]; grind

private theorem det4_sub_col3_of_2 (a b c d : Vec4) :
    det4 a b c (subVec4 d c) = det4 a b c d := by
  cases a; cases b; cases c; cases d; simp only [det4, det3, det2, subVec4]; grind

private theorem det4_sub_col2_of_0 (a b c d : Vec4) :
    det4 a b (subVec4 c a) d = det4 a b c d := by
  cases a; cases b; cases c; cases d; simp only [det4, det3, det2, subVec4]; grind

private theorem det4_sub_col2_of_1 (a b c d : Vec4) :
    det4 a b (subVec4 c b) d = det4 a b c d := by
  cases a; cases b; cases c; cases d; simp only [det4, det3, det2, subVec4]; grind

private theorem det4_sub_col1_of_0 (a b c d : Vec4) :
    det4 a (subVec4 b a) c d = det4 a b c d := by
  cases a; cases b; cases c; cases d; simp only [det4, det3, det2, subVec4]; grind

private theorem det4_eq_23 (a b c : Vec4) : det4 a b c c = 0 := by
  cases a; cases b; cases c; simp only [det4, det3, det2]; grind

private theorem det4_swap23 (a b c d : Vec4) : det4 a b d c = -det4 a b c d := by
  cases a; cases b; cases c; cases d; simp only [det4, det3, det2]; grind

private theorem det4_swap12 (a b c d : Vec4) : det4 a c b d = -det4 a b c d := by
  cases a; cases b; cases c; cases d; simp only [det4, det3, det2]; grind

private theorem det4_swap01 (a b c d : Vec4) : det4 b a c d = -det4 a b c d := by
  cases a; cases b; cases c; cases d; simp only [det4, det3, det2]; grind

private theorem det5_sub_col4_of_2 (a b c d e : Vec5) :
    det5 a b c d (subVec5 e c) = det5 a b c d e := by
  cases a with | mk a0 a1 a2 a3 a4 =>
  cases b with | mk b0 b1 b2 b3 b4 =>
  cases c with | mk c0 c1 c2 c3 c4 =>
  cases d with | mk d0 d1 d2 d3 d4 =>
  cases e with | mk e0 e1 e2 e3 e4 =>
  simp only [det5, subVec5]
  have h1 := det4_sub_col3_of_1 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  have h2 := det4_sub_col3_of_1 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  have h3 := det4_sub_col3_of_2 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨e1,e2,e3,e4⟩
  have h5 := det4_swap23 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩
  simp only [subVec4] at h1 h2 h3
  rw [h1, h2, h3]
  have hsub : det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1-c1,e2-c2,e3-c3,e4-c4⟩ =
              det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ -
              det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨d1,d2,d3,d4⟩ ⟨c1,c2,c3,c4⟩ := by
    simp only [det4, det3, det2]; grind
  rw [hsub, h5]
  grind

private theorem det5_sub_col3_of_1 (a b c d e : Vec5) :
    det5 a b c (subVec5 d b) e = det5 a b c d e := by
  cases a with | mk a0 a1 a2 a3 a4 =>
  cases b with | mk b0 b1 b2 b3 b4 =>
  cases c with | mk c0 c1 c2 c3 c4 =>
  cases d with | mk d0 d1 d2 d3 d4 =>
  cases e with | mk e0 e1 e2 e3 e4 =>
  simp only [det5, subVec5]
  have h1 := det4_sub_col2_of_0 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  have h2 := det4_sub_col2_of_1 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  have h3 := det4_sub_col3_of_1 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩
  have h4 := det4_swap12 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨e1,e2,e3,e4⟩
  simp only [subVec4] at h1 h2 h3
  rw [h1, h2, h3]
  have hsub : det4 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1-b1,d2-b2,d3-b3,d4-b4⟩ ⟨e1,e2,e3,e4⟩ =
              det4 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ -
              det4 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨b1,b2,b3,b4⟩ ⟨e1,e2,e3,e4⟩ := by
    simp only [det4, det3, det2]; grind
  rw [hsub, h4]
  grind

private theorem det5_sub_col2_of_0 (a b c d e : Vec5) :
    det5 a b (subVec5 c a) d e = det5 a b c d e := by
  cases a with | mk a0 a1 a2 a3 a4 =>
  cases b with | mk b0 b1 b2 b3 b4 =>
  cases c with | mk c0 c1 c2 c3 c4 =>
  cases d with | mk d0 d1 d2 d3 d4 =>
  cases e with | mk e0 e1 e2 e3 e4 =>
  simp only [det5, subVec5]
  have h1 := det4_sub_col1_of_0 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  have h2 := det4_sub_col2_of_0 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨e1,e2,e3,e4⟩
  have h3 := det4_sub_col2_of_0 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩
  have h4 := det4_swap01 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  simp only [subVec4] at h1 h2 h3
  rw [h1, h2, h3]
  have hsub : det4 ⟨b1,b2,b3,b4⟩ ⟨c1-a1,c2-a2,c3-a3,c4-a4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ =
              det4 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ -
              det4 ⟨b1,b2,b3,b4⟩ ⟨a1,a2,a3,a4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ := by
    simp only [det4, det3, det2]; grind
  rw [hsub, h4]
  grind

private theorem det5_sub_col4_of_1 (a b c d e : Vec5) :
    det5 a b c d (subVec5 e b) = det5 a b c d e := by
  cases a with | mk a0 a1 a2 a3 a4 =>
  cases b with | mk b0 b1 b2 b3 b4 =>
  cases c with | mk c0 c1 c2 c3 c4 =>
  cases d with | mk d0 d1 d2 d3 d4 =>
  cases e with | mk e0 e1 e2 e3 e4 =>
  simp only [det5, subVec5]
  have h1 := det4_sub_col3_of_0 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  have h2 := det4_sub_col3_of_1 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  have h3 := det4_sub_col3_of_1 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨e1,e2,e3,e4⟩
  have h4 := det4_swap12 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩
  have h5 := det4_swap23 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨b1,b2,b3,b4⟩ ⟨d1,d2,d3,d4⟩
  simp only [subVec4] at h1 h2 h3
  rw [h1, h2, h3]
  have hsub : det4 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1-b1,e2-b2,e3-b3,e4-b4⟩ =
              det4 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ -
              det4 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨b1,b2,b3,b4⟩ := by
    simp only [det4, det3, det2]; grind
  rw [hsub, h5, h4]
  grind

private theorem det5_sub_col3_of_0 (a b c d e : Vec5) :
    det5 a b c (subVec5 d a) e = det5 a b c d e := by
  cases a with | mk a0 a1 a2 a3 a4 =>
  cases b with | mk b0 b1 b2 b3 b4 =>
  cases c with | mk c0 c1 c2 c3 c4 =>
  cases d with | mk d0 d1 d2 d3 d4 =>
  cases e with | mk e0 e1 e2 e3 e4 =>
  simp only [det5, subVec5]
  have h1 := det4_sub_col2_of_0 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  have h2 := det4_sub_col2_of_0 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  have h3 := det4_sub_col3_of_0 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩
  have h4 := det4_swap01 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨e1,e2,e3,e4⟩
  have h5 := det4_swap12 ⟨b1,b2,b3,b4⟩ ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨e1,e2,e3,e4⟩
  simp only [subVec4] at h1 h2 h3
  rw [h1, h2, h3]
  have hsub : det4 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1-a1,d2-a2,d3-a3,d4-a4⟩ ⟨e1,e2,e3,e4⟩ =
              det4 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ -
              det4 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨a1,a2,a3,a4⟩ ⟨e1,e2,e3,e4⟩ := by
    simp only [det4, det3, det2]; grind
  rw [hsub, h5, h4]
  grind

private theorem det5_lin_col2 (a b cv1 cv2 d e : Vec5) :
    det5 a b (subVec5 cv1 cv2) d e = det5 a b cv1 d e - det5 a b cv2 d e := by
  cases a with | mk a0 a1 a2 a3 a4 =>
  cases b with | mk b0 b1 b2 b3 b4 =>
  cases cv1 with | mk c0 c1 c2 c3 c4 =>
  cases cv2 with | mk x0 x1 x2 x3 x4 =>
  cases d with | mk d0 d1 d2 d3 d4 =>
  cases e with | mk e0 e1 e2 e3 e4 =>
  simp only [det5, subVec5]
  have l1 : det4 ⟨b1,b2,b3,b4⟩ ⟨c1-x1,c2-x2,c3-x3,c4-x4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ =
            det4 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ -
            det4 ⟨b1,b2,b3,b4⟩ ⟨x1,x2,x3,x4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ := by
    simp only [det4, det3, det2]; grind
  have l2 : det4 ⟨a1,a2,a3,a4⟩ ⟨c1-x1,c2-x2,c3-x3,c4-x4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ =
            det4 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ -
            det4 ⟨a1,a2,a3,a4⟩ ⟨x1,x2,x3,x4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ := by
    simp only [det4, det3, det2]; grind
  have l3 : det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1-x1,c2-x2,c3-x3,c4-x4⟩ ⟨e1,e2,e3,e4⟩ =
            det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨e1,e2,e3,e4⟩ -
            det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨x1,x2,x3,x4⟩ ⟨e1,e2,e3,e4⟩ := by
    simp only [det4, det3, det2]; grind
  have l4 : det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1-x1,c2-x2,c3-x3,c4-x4⟩ ⟨d1,d2,d3,d4⟩ =
            det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ -
            det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨x1,x2,x3,x4⟩ ⟨d1,d2,d3,d4⟩ := by
    simp only [det4, det3, det2]; grind
  rw [l1, l2, l3, l4]
  grind

private theorem det5_lin_col3 (a b c dv1 dv2 e : Vec5) :
    det5 a b c (subVec5 dv1 dv2) e = det5 a b c dv1 e - det5 a b c dv2 e := by
  cases a with | mk a0 a1 a2 a3 a4 =>
  cases b with | mk b0 b1 b2 b3 b4 =>
  cases c with | mk c0 c1 c2 c3 c4 =>
  cases dv1 with | mk d0 d1 d2 d3 d4 =>
  cases dv2 with | mk x0 x1 x2 x3 x4 =>
  cases e with | mk e0 e1 e2 e3 e4 =>
  simp only [det5, subVec5]
  have l1 : det4 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1-x1,d2-x2,d3-x3,d4-x4⟩ ⟨e1,e2,e3,e4⟩ =
            det4 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ -
            det4 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨x1,x2,x3,x4⟩ ⟨e1,e2,e3,e4⟩ := by
    simp only [det4, det3, det2]; grind
  have l2 : det4 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1-x1,d2-x2,d3-x3,d4-x4⟩ ⟨e1,e2,e3,e4⟩ =
            det4 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ -
            det4 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨x1,x2,x3,x4⟩ ⟨e1,e2,e3,e4⟩ := by
    simp only [det4, det3, det2]; grind
  have l3 : det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨d1-x1,d2-x2,d3-x3,d4-x4⟩ ⟨e1,e2,e3,e4⟩ =
            det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ -
            det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨x1,x2,x3,x4⟩ ⟨e1,e2,e3,e4⟩ := by
    simp only [det4, det3, det2]; grind
  have l4 : det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1-x1,d2-x2,d3-x3,d4-x4⟩ =
            det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ -
            det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨x1,x2,x3,x4⟩ := by
    simp only [det4, det3, det2]; grind
  rw [l1, l2, l3, l4]
  grind

private theorem det5_lin_col4 (a b c d ev1 ev2 : Vec5) :
    det5 a b c d (subVec5 ev1 ev2) = det5 a b c d ev1 - det5 a b c d ev2 := by
  cases a with | mk a0 a1 a2 a3 a4 =>
  cases b with | mk b0 b1 b2 b3 b4 =>
  cases c with | mk c0 c1 c2 c3 c4 =>
  cases d with | mk d0 d1 d2 d3 d4 =>
  cases ev1 with | mk e0 e1 e2 e3 e4 =>
  cases ev2 with | mk x0 x1 x2 x3 x4 =>
  simp only [det5, subVec5]
  have l1 : det4 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1-x1,e2-x2,e3-x3,e4-x4⟩ =
            det4 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ -
            det4 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨x1,x2,x3,x4⟩ := by
    simp only [det4, det3, det2]; grind
  have l2 : det4 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1-x1,e2-x2,e3-x3,e4-x4⟩ =
            det4 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ -
            det4 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨x1,x2,x3,x4⟩ := by
    simp only [det4, det3, det2]; grind
  have l3 : det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1-x1,e2-x2,e3-x3,e4-x4⟩ =
            det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩ -
            det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨d1,d2,d3,d4⟩ ⟨x1,x2,x3,x4⟩ := by
    simp only [det4, det3, det2]; grind
  have l4 : det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨e1-x1,e2-x2,e3-x3,e4-x4⟩ =
            det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨e1,e2,e3,e4⟩ -
            det4 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨x1,x2,x3,x4⟩ := by
    simp only [det4, det3, det2]; grind
  rw [l1, l2, l3, l4]
  grind

private theorem det5_swap01 (a b c d e : Vec5) : det5 b a c d e = -det5 a b c d e := by
  cases a with | mk a0 a1 a2 a3 a4 =>
  cases b with | mk b0 b1 b2 b3 b4 =>
  cases c with | mk c0 c1 c2 c3 c4 =>
  cases d with | mk d0 d1 d2 d3 d4 =>
  cases e with | mk e0 e1 e2 e3 e4 =>
  simp only [det5]
  have s1 := det4_swap01 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  have s2 := det4_swap01 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨e1,e2,e3,e4⟩
  have s3 := det4_swap01 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩
  rw [s1, s2, s3]
  grind

private theorem det5_swap12 (a b c d e : Vec5) : det5 a c b d e = -det5 a b c d e := by
  cases a with | mk a0 a1 a2 a3 a4 =>
  cases b with | mk b0 b1 b2 b3 b4 =>
  cases c with | mk c0 c1 c2 c3 c4 =>
  cases d with | mk d0 d1 d2 d3 d4 =>
  cases e with | mk e0 e1 e2 e3 e4 =>
  simp only [det5]
  have s1 := det4_swap01 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  have s2 := det4_swap12 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨e1,e2,e3,e4⟩
  have s3 := det4_swap12 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩
  rw [s1, s2, s3]
  grind

private theorem det5_swap23 (a b c d e : Vec5) : det5 a b d c e = -det5 a b c d e := by
  cases a with | mk a0 a1 a2 a3 a4 =>
  cases b with | mk b0 b1 b2 b3 b4 =>
  cases c with | mk c0 c1 c2 c3 c4 =>
  cases d with | mk d0 d1 d2 d3 d4 =>
  cases e with | mk e0 e1 e2 e3 e4 =>
  simp only [det5]
  have s1 := det4_swap12 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  have s2 := det4_swap12 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  have s3 := det4_swap23 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩
  rw [s1, s2, s3]
  grind

private theorem det5_swap34 (a b c d e : Vec5) : det5 a b c e d = -det5 a b c d e := by
  cases a with | mk a0 a1 a2 a3 a4 =>
  cases b with | mk b0 b1 b2 b3 b4 =>
  cases c with | mk c0 c1 c2 c3 c4 =>
  cases d with | mk d0 d1 d2 d3 d4 =>
  cases e with | mk e0 e1 e2 e3 e4 =>
  simp only [det5]
  have s1 := det4_swap23 ⟨b1,b2,b3,b4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  have s2 := det4_swap23 ⟨a1,a2,a3,a4⟩ ⟨c1,c2,c3,c4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  have s3 := det4_swap23 ⟨a1,a2,a3,a4⟩ ⟨b1,b2,b3,b4⟩ ⟨d1,d2,d3,d4⟩ ⟨e1,e2,e3,e4⟩
  rw [s1, s2, s3]
  grind

private theorem det6_sub_col3_of_0 (v0 v1 v2 v3 v4 v5 : Vec6) :
    det6 v0 v1 v2 (subVec6 v3 v0) v4 v5 = det6 v0 v1 v2 v3 v4 v5 := by
  cases v0 with | mk a0 a1 a2 a3 a4 a5 =>
  cases v1 with | mk b0 b1 b2 b3 b4 b5 =>
  cases v2 with | mk c0 c1 c2 c3 c4 c5 =>
  cases v3 with | mk d0 d1 d2 d3 d4 d5 =>
  cases v4 with | mk e0 e1 e2 e3 e4 e5 =>
  cases v5 with | mk f0 f1 f2 f3 f4 f5 =>
  simp only [det6, subVec6]
  have h1 := det5_lin_col2 ⟨b1,b2,b3,b4,b5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨a1,a2,a3,a4,a5⟩ ⟨e1,e2,e3,e4,e5⟩ ⟨f1,f2,f3,f4,f5⟩
  have h2 := det5_sub_col2_of_0 ⟨a1,a2,a3,a4,a5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨e1,e2,e3,e4,e5⟩ ⟨f1,f2,f3,f4,f5⟩
  have h3 := det5_sub_col2_of_0 ⟨a1,a2,a3,a4,a5⟩ ⟨b1,b2,b3,b4,b5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨e1,e2,e3,e4,e5⟩ ⟨f1,f2,f3,f4,f5⟩
  have h4 := det5_sub_col3_of_0 ⟨a1,a2,a3,a4,a5⟩ ⟨b1,b2,b3,b4,b5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨f1,f2,f3,f4,f5⟩
  have h5 := det5_sub_col3_of_0 ⟨a1,a2,a3,a4,a5⟩ ⟨b1,b2,b3,b4,b5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨e1,e2,e3,e4,e5⟩
  have hs1 := det5_swap12 ⟨b1,b2,b3,b4,b5⟩ ⟨a1,a2,a3,a4,a5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨e1,e2,e3,e4,e5⟩ ⟨f1,f2,f3,f4,f5⟩
  have hs2 := det5_swap01 ⟨a1,a2,a3,a4,a5⟩ ⟨b1,b2,b3,b4,b5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨e1,e2,e3,e4,e5⟩ ⟨f1,f2,f3,f4,f5⟩
  simp only [subVec5] at h1 h2 h3 h4 h5
  rw [h1, h2, h3, h4, h5, hs1, hs2]
  grind

private theorem det6_sub_col4_of_1 (v0 v1 v2 v3 v4 v5 : Vec6) :
    det6 v0 v1 v2 v3 (subVec6 v4 v1) v5 = det6 v0 v1 v2 v3 v4 v5 := by
  cases v0 with | mk a0 a1 a2 a3 a4 a5 =>
  cases v1 with | mk b0 b1 b2 b3 b4 b5 =>
  cases v2 with | mk c0 c1 c2 c3 c4 c5 =>
  cases v3 with | mk d0 d1 d2 d3 d4 d5 =>
  cases v4 with | mk e0 e1 e2 e3 e4 e5 =>
  cases v5 with | mk f0 f1 f2 f3 f4 f5 =>
  simp only [det6, subVec6]
  have h1 := det5_sub_col3_of_0 ⟨b1,b2,b3,b4,b5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨e1,e2,e3,e4,e5⟩ ⟨f1,f2,f3,f4,f5⟩
  have h2 := det5_lin_col3 ⟨a1,a2,a3,a4,a5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨e1,e2,e3,e4,e5⟩ ⟨b1,b2,b3,b4,b5⟩ ⟨f1,f2,f3,f4,f5⟩
  have h3 := det5_sub_col3_of_1 ⟨a1,a2,a3,a4,a5⟩ ⟨b1,b2,b3,b4,b5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨e1,e2,e3,e4,e5⟩ ⟨f1,f2,f3,f4,f5⟩
  have h4 := det5_sub_col3_of_1 ⟨a1,a2,a3,a4,a5⟩ ⟨b1,b2,b3,b4,b5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨e1,e2,e3,e4,e5⟩ ⟨f1,f2,f3,f4,f5⟩
  have h5 := det5_sub_col4_of_1 ⟨a1,a2,a3,a4,a5⟩ ⟨b1,b2,b3,b4,b5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨e1,e2,e3,e4,e5⟩
  have hs1 := det5_swap23 ⟨a1,a2,a3,a4,a5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨b1,b2,b3,b4,b5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨f1,f2,f3,f4,f5⟩
  have hs2 := det5_swap12 ⟨a1,a2,a3,a4,a5⟩ ⟨b1,b2,b3,b4,b5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨f1,f2,f3,f4,f5⟩
  simp only [subVec5] at h1 h2 h3 h4 h5
  rw [h1, h2, h3, h4, h5, hs1, hs2]
  grind

private theorem det6_sub_col5_of_2 (v0 v1 v2 v3 v4 v5 : Vec6) :
    det6 v0 v1 v2 v3 v4 (subVec6 v5 v2) = det6 v0 v1 v2 v3 v4 v5 := by
  cases v0 with | mk a0 a1 a2 a3 a4 a5 =>
  cases v1 with | mk b0 b1 b2 b3 b4 b5 =>
  cases v2 with | mk c0 c1 c2 c3 c4 c5 =>
  cases v3 with | mk d0 d1 d2 d3 d4 d5 =>
  cases v4 with | mk e0 e1 e2 e3 e4 e5 =>
  cases v5 with | mk f0 f1 f2 f3 f4 f5 =>
  simp only [det6, subVec6]
  have h1 := det5_sub_col4_of_1 ⟨b1,b2,b3,b4,b5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨e1,e2,e3,e4,e5⟩ ⟨f1,f2,f3,f4,f5⟩
  have h2 := det5_sub_col4_of_1 ⟨a1,a2,a3,a4,a5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨e1,e2,e3,e4,e5⟩ ⟨f1,f2,f3,f4,f5⟩
  have h3 := det5_lin_col4 ⟨a1,a2,a3,a4,a5⟩ ⟨b1,b2,b3,b4,b5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨e1,e2,e3,e4,e5⟩ ⟨f1,f2,f3,f4,f5⟩ ⟨c1,c2,c3,c4,c5⟩
  have h4 := det5_sub_col4_of_2 ⟨a1,a2,a3,a4,a5⟩ ⟨b1,b2,b3,b4,b5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨e1,e2,e3,e4,e5⟩ ⟨f1,f2,f3,f4,f5⟩
  have h5 := det5_sub_col4_of_2 ⟨a1,a2,a3,a4,a5⟩ ⟨b1,b2,b3,b4,b5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨f1,f2,f3,f4,f5⟩
  have hs1 := det5_swap34 ⟨a1,a2,a3,a4,a5⟩ ⟨b1,b2,b3,b4,b5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨e1,e2,e3,e4,e5⟩
  have hs2 := det5_swap23 ⟨a1,a2,a3,a4,a5⟩ ⟨b1,b2,b3,b4,b5⟩ ⟨c1,c2,c3,c4,c5⟩ ⟨d1,d2,d3,d4,d5⟩ ⟨e1,e2,e3,e4,e5⟩
  simp only [subVec5] at h1 h2 h3 h4 h5
  rw [h1, h2, h3, h4, h5, hs1, hs2]
  grind

private theorem det5_block_zero_odd_cols
    (a1 a2 a3 a4 a5 b1 b2 b3 b4 b5 u1 u3 u5 v1 v3 v5 w1 w3 w5 : Int) :
    det5 ⟨a1, a2, a3, a4, a5⟩ ⟨b1, b2, b3, b4, b5⟩
         ⟨u1, 0, u3, 0, u5⟩ ⟨v1, 0, v3, 0, v5⟩ ⟨w1, 0, w3, 0, w5⟩ =
      -det2 a2 b2 a4 b4 * det3 u1 v1 w1 u3 v3 w3 u5 v5 w5 := by
  simp only [det5, det4, det3, det2]
  grind

/-- Theorem 7: Exact 6th-order parity Wronskian block factorization (`N = 6`).
    For any three 6-component jets `u, v, w`, the recursive-cofactor `6 x 6`
    matching determinant `det [u, v, w, P_6 u, P_6 v, P_6 w]` factors identically as
    `+8 * D_-(u, v, w) * D_+(u, v, w)`. -/
theorem wronskian6_parity_factorization (u v w : Vec6) :
    det6 u v w (P6 u) (P6 v) (P6 w) = 8 * Dminus6 u v w * Dplus6 u v w := by
  rw [← det6_sub_col3_of_0 u v w (P6 u) (P6 v) (P6 w)]
  rw [← det6_sub_col4_of_1 u v w (subVec6 (P6 u) u) (P6 v) (P6 w)]
  rw [← det6_sub_col5_of_2 u v w (subVec6 (P6 u) u) (subVec6 (P6 v) v) (P6 w)]
  cases u with | mk u0 u1 u2 u3 u4 u5 =>
  cases v with | mk v0 v1 v2 v3 v4 v5 =>
  cases w with | mk w0 w1 w2 w3 w4 w5 =>
  simp only [det6, subVec6, P6, Dminus6, Dplus6]
  have hz0 : u0 - u0 = 0 := by omega
  have hz1 : v0 - v0 = 0 := by omega
  have hz2 : w0 - w0 = 0 := by omega
  have hz3 : u2 - u2 = 0 := by omega
  have hz4 : v2 - v2 = 0 := by omega
  have hz5 : w2 - w2 = 0 := by omega
  have hz6 : u4 - u4 = 0 := by omega
  have hz7 : v4 - v4 = 0 := by omega
  have hz8 : w4 - w4 = 0 := by omega
  rw [hz0, hz1, hz2, hz3, hz4, hz5, hz6, hz7, hz8]
  rw [det5_block_zero_odd_cols, det5_block_zero_odd_cols, det5_block_zero_odd_cols]
  simp only [det3, det2]
  grind

/-- Theorem 8: Genuine Lagrangian `2 even + 1 odd` 3-fold degeneracy witness at `N = 6`.
    For arbitrary parameters `u4, u2`, the vectors `u = e_0`, `v = e_2`, and
    `w = (0, 1, 0, -u4, 0, u4^2 - u2)` are linearly independent, satisfy `P_6 u = u`,
    `P_6 v = v`, `P_6 w = -w`, make `D_- = D_+ = 0` and all nine `2 x 2` minors of `M_o`
    vanish (`rank M_o = 1`), and span a genuine Lagrangian 3-plane in `LGr(3, 6)`
    (`omega_6 = 0` identically on all pairs). -/
theorem wronskian6_triple_degeneracy_witness (u4 u2 : Int) :
    let u : Vec6 := ⟨1, 0, 0, 0, 0, 0⟩
    let v : Vec6 := ⟨0, 0, 1, 0, 0, 0⟩
    let w : Vec6 := ⟨0, 1, 0, -u4, 0, u4 * u4 - u2⟩
    (∀ a b c : Int, linComb6 a b c u v w = ⟨0, 0, 0, 0, 0, 0⟩ → a = 0 ∧ b = 0 ∧ c = 0) ∧
    Dminus6 u v w = 0 ∧ Dplus6 u v w = 0 ∧
    det2 u.x1 v.x1 u.x3 v.x3 = 0 ∧ det2 u.x1 w.x1 u.x3 w.x3 = 0 ∧ det2 v.x1 w.x1 v.x3 w.x3 = 0 ∧
    det2 u.x1 v.x1 u.x5 v.x5 = 0 ∧ det2 u.x1 w.x1 u.x5 w.x5 = 0 ∧ det2 v.x1 w.x1 v.x5 w.x5 = 0 ∧
    det2 u.x3 v.x3 u.x5 v.x5 = 0 ∧ det2 u.x3 w.x3 u.x5 w.x5 = 0 ∧ det2 v.x3 w.x3 v.x5 w.x5 = 0 ∧
    P6 u = u ∧ P6 v = v ∧ P6 w = neg6 w ∧
    omega6 u4 u2 u v = 0 ∧ omega6 u4 u2 u w = 0 ∧ omega6 u4 u2 v w = 0 := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro a b c h
    simp only [linComb6] at h
    injection h with h0 h1 h2 _ _ _
    omega
  · simp only [Dminus6, det3, det2]; grind
  · simp only [Dplus6, det3, det2]; grind
  · simp only [det2]; grind
  · simp only [det2]; grind
  · simp only [det2]; grind
  · simp only [det2]; grind
  · simp only [det2]; grind
  · simp only [det2]; grind
  · simp only [det2]; grind
  · simp only [det2]; grind
  · simp only [det2]; grind
  · simp only [P6]; rfl
  · simp only [P6]; rfl
  · simp only [P6, neg6]; grind
  · simp only [omega6]; grind
  · simp only [omega6]; grind
  · simp only [omega6]; grind

/-- Explicit `6 x 6` outer-product matrix `Pi = U U^T` for basis columns `U = [u, v, w]`. -/
def proj6 (u v w : Vec6) (r c : Fin 6) : Int :=
  vec6At u r * vec6At u c + vec6At v r * vec6At v c + vec6At w r * vec6At w c

/-- Parity-conjugated matrix `(P_6 M P_6)_{rc} = (-1)^r M_{rc} (-1)^c`. -/
def conjP6 (M : Fin 6 → Fin 6 → Int) (r c : Fin 6) : Int :=
  paritySign6 r * M r c * paritySign6 c

/-- Gauge-invariant `3 x 3` parity-commutation block `B_{ij} = (M_e M_o^T)_{ij}`. -/
def commBlock6 (u v w : Vec6) (i j : Fin 3) : Int :=
  proj6 u v w ⟨2 * i.val, by omega⟩ ⟨2 * j.val + 1, by omega⟩

/-- Right action `[u, v, w] * Q` of a `3 x 3` basis-change matrix `Q` on three `Vec6` columns. -/
def rightMul6Col (u v w : Vec6) (q0 q1 q2 : Int) : Vec6 :=
  linComb6 q0 q1 q2 u v w

/-- Theorem 9: Full gauge-invariant parity commutation criterion (`N = 6`).
    For any three `Vec6` columns `U = [u, v, w]` with projector `Pi = U U^T`:
      (i) Exact equivalence `P_6 Pi P_6 = Pi  <==>  B = M_e M_o^T = 0`;
     (ii) Exact scaled-orthogonal / `O(3)` gauge invariance: for any `3 x 3` matrix `Q`
          with `Q Q^T = s I_3`, writing `[u', v', w'] = U Q` gives `Pi(UQ) = s Pi(U)` and
          `B(UQ) = s B(U)` (exact `O(3)` invariance at `s = 1`);
    (iii) Exact converse on orthonormal / scaled-orthogonal frames (`U^T U = s I_3`):
          `B = 0` implies `s * (P_6 U) = U * (U^T P_6 U)` entrywise (so `P_6 V_+ = V_+`
          whenever `s != 0`);
     (iv) Every `2 even + 1 odd` triple satisfies `B = 0` identically. -/
theorem n6_gauge_invariant_commutation_criterion (u v w : Vec6) :
    ((∀ r c : Fin 6, conjP6 (proj6 u v w) r c = proj6 u v w r c) ↔
     (∀ i j : Fin 3, commBlock6 u v w i j = 0)) ∧
    (∀ (Q : Fin 3 → Fin 3 → Int) (s : Int),
      (∀ a b : Fin 3,
        Q a 0 * Q b 0 + Q a 1 * Q b 1 + Q a 2 * Q b 2 = if a = b then s else 0) →
      let u' := rightMul6Col u v w (Q 0 0) (Q 1 0) (Q 2 0)
      let v' := rightMul6Col u v w (Q 0 1) (Q 1 1) (Q 2 1)
      let w' := rightMul6Col u v w (Q 0 2) (Q 1 2) (Q 2 2)
      (∀ r c : Fin 6, proj6 u' v' w' r c = s * proj6 u v w r c) ∧
      (∀ i j : Fin 3, commBlock6 u' v' w' i j = s * commBlock6 u v w i j)) ∧
    (∀ s : Int,
      dot6 u u = s → dot6 v v = s → dot6 w w = s →
      dot6 u v = 0 → dot6 u w = 0 → dot6 v w = 0 →
      (∀ i j : Fin 3, commBlock6 u v w i j = 0) →
      ∀ r : Fin 6,
        s * vec6At (P6 u) r =
          vec6At u r * dot6 u (P6 u) + vec6At v r * dot6 v (P6 u) + vec6At w r * dot6 w (P6 u) ∧
        s * vec6At (P6 v) r =
          vec6At u r * dot6 u (P6 v) + vec6At v r * dot6 v (P6 v) + vec6At w r * dot6 w (P6 v) ∧
        s * vec6At (P6 w) r =
          vec6At u r * dot6 u (P6 w) + vec6At v r * dot6 v (P6 w) + vec6At w r * dot6 w (P6 w)) ∧
    (∀ u0 u2 u4 v0 v2 v4 w1 w3 w5 : Int, ∀ i j : Fin 3,
      commBlock6 ⟨u0, 0, u2, 0, u4, 0⟩ ⟨v0, 0, v2, 0, v4, 0⟩ ⟨0, w1, 0, w3, 0, w5⟩ i j = 0) := by
  have heq : (∀ r c : Fin 6, conjP6 (proj6 u v w) r c = proj6 u v w r c) ↔
             (∀ i j : Fin 3, commBlock6 u v w i j = 0) := by
    constructor
    · intro h i j
      have hij := h ⟨2 * i.val, by omega⟩ ⟨2 * j.val + 1, by omega⟩
      unfold commBlock6
      unfold conjP6 paritySign6 at hij
      have he : (2 * i.val) % 2 = 0 := by omega
      have ho : (2 * j.val + 1) % 2 ≠ 0 := by omega
      simp only [he, ho, ↓reduceIte] at hij
      omega
    · intro hB r c
      unfold conjP6 paritySign6
      by_cases hr : r.val % 2 = 0 <;> by_cases hc : c.val % 2 = 0
      · simp only [hr, hc, ↓reduceIte]; grind
      · simp only [hr, hc, ↓reduceIte]
        have h0 := hB ⟨r.val / 2, by omega⟩ ⟨c.val / 2, by omega⟩
        unfold commBlock6 at h0
        have hr' : (⟨2 * (r.val / 2), by omega⟩ : Fin 6) = r := by
          apply Fin.ext; dsimp; omega
        have hc' : (⟨2 * (c.val / 2) + 1, by omega⟩ : Fin 6) = c := by
          apply Fin.ext; dsimp; omega
        rw [hr', hc'] at h0
        omega
      · simp only [hr, hc, ↓reduceIte]
        have h0 := hB ⟨c.val / 2, by omega⟩ ⟨r.val / 2, by omega⟩
        unfold commBlock6 at h0
        have hr' : (⟨2 * (r.val / 2) + 1, by omega⟩ : Fin 6) = r := by
          apply Fin.ext; dsimp; omega
        have hc' : (⟨2 * (c.val / 2), by omega⟩ : Fin 6) = c := by
          apply Fin.ext; dsimp; omega
        rw [hc', hr'] at h0
        have hsym : proj6 u v w r c = proj6 u v w c r := by
          unfold proj6; grind
        omega
      · simp only [hr, hc, ↓reduceIte]; grind
  refine ⟨heq, ?_, ?_, ?_⟩
  · intro Q s hQ
    dsimp only
    have hproj : ∀ r c : Fin 6,
        proj6 (rightMul6Col u v w (Q 0 0) (Q 1 0) (Q 2 0))
              (rightMul6Col u v w (Q 0 1) (Q 1 1) (Q 2 1))
              (rightMul6Col u v w (Q 0 2) (Q 1 2) (Q 2 2)) r c = s * proj6 u v w r c := by
      have h00 := hQ 0 0; have h11 := hQ 1 1; have h22 := hQ 2 2
      have h01 := hQ 0 1; have h02 := hQ 0 2; have h12 := hQ 1 2
      simp only [↓reduceIte] at h00 h11 h22
      have hne01 : (0 : Fin 3) ≠ 1 := by decide
      have hne02 : (0 : Fin 3) ≠ 2 := by decide
      have hne12 : (1 : Fin 3) ≠ 2 := by decide
      simp only [hne01, hne02, hne12, ↓reduceIte] at h01 h02 h12
      intro r c
      have hvec : ∀ (k : Fin 6) (q0 q1 q2 : Int),
          vec6At (rightMul6Col u v w q0 q1 q2) k = q0 * vec6At u k + q1 * vec6At v k + q2 * vec6At w k := by
        intro k q0 q1 q2
        rcases k with ⟨kv, hkv⟩
        cases u; cases v; cases w
        match kv, hkv with
        | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ => rfl
      unfold proj6
      rw [hvec r, hvec c, hvec r, hvec c, hvec r, hvec c]
      grind
    refine ⟨hproj, ?_⟩
    intro i j
    exact hproj ⟨2 * i.val, by omega⟩ ⟨2 * j.val + 1, by omega⟩
  · intro s huu hvv hww huv huw hvw hB r
    have hcomm := heq.mpr hB
    -- For any column x in {u, v, w}, sum_c Pi_{rc} (P6 x)_c = sum_c (P6 Pi P6)_{rc} (P6 x)_c
    -- = paritySign6 r * sum_c Pi_{rc} x_c = paritySign6 r * (u_r (u.x) + v_r (v.x) + w_r (w.x))!
    have hstep : ∀ x : Vec6,
        vec6At u r * dot6 u (P6 x) + vec6At v r * dot6 v (P6 x) + vec6At w r * dot6 w (P6 x) =
        paritySign6 r * (vec6At u r * dot6 u x + vec6At v r * dot6 v x + vec6At w r * dot6 w x) := by
      intro x
      have hc0 := hcomm r ⟨0, by omega⟩
      have hc1 := hcomm r ⟨1, by omega⟩
      have hc2 := hcomm r ⟨2, by omega⟩
      have hc3 := hcomm r ⟨3, by omega⟩
      have hc4 := hcomm r ⟨4, by omega⟩
      have hc5 := hcomm r ⟨5, by omega⟩
      unfold conjP6 proj6 paritySign6 at hc0 hc1 hc2 hc3 hc4 hc5
      simp only [↓reduceIte] at hc0 hc1 hc2 hc3 hc4 hc5
      unfold dot6 P6 paritySign6
      rcases r with ⟨rv, hrv⟩
      cases u; cases v; cases w; cases x
      match rv, hrv with
      | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ =>
        simp only [vec6At] at hc0 hc1 hc2 hc3 hc4 hc5 ⊢
        grind
    have hp6 : ∀ x : Vec6, paritySign6 r * vec6At x r = vec6At (P6 x) r := by
      intro x
      rcases r with ⟨rv, hrv⟩
      cases x
      match rv, hrv with
      | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ =>
        simp only [paritySign6, vec6At, P6]; grind
    have hvu : dot6 v u = 0 := by cases u; cases v; unfold dot6 at huv ⊢; grind
    have hwu : dot6 w u = 0 := by cases u; cases w; unfold dot6 at huw ⊢; grind
    have hwv : dot6 w v = 0 := by cases v; cases w; unfold dot6 at hvw ⊢; grind
    refine ⟨?_, ?_, ?_⟩
    · rw [hstep u, huu, hvu, hwu, ← hp6 u]; grind
    · rw [hstep v, huv, hvv, hwv, ← hp6 v]; grind
    · rw [hstep w, huw, hvw, hww, ← hp6 w]; grind
  · intro u0 u2 u4 v0 v2 v4 w1 w3 w5 i j
    unfold commBlock6 proj6
    rcases i with ⟨iv, hiv⟩
    rcases j with ⟨jv, hjv⟩
    match iv, hiv, jv, hjv with
    | 0, _, 0, _ | 0, _, 1, _ | 0, _, 2, _
    | 1, _, 0, _ | 1, _, 1, _ | 1, _, 2, _
    | 2, _, 0, _ | 2, _, 1, _ | 2, _, 2, _ =>
      simp only [vec6At]; grind

/-- Theorem 10: The 6th-order ODE symplectic form `omega_6` is skew-symmetric,
    parity-anti-invariant (`omega_6(P_6 x, P_6 y) = -omega_6(x, y)`), vanishes identically
    on `E_even` and `E_odd` (complementary Lagrangian 3-planes), and is conserved identically
    along the 6th-order ODE `psi^(6) + u4 psi^(4) + u2 psi'' - q psi = 0`. -/
theorem n6_symplectic_form_antisymmetric_lagrangian_and_conserved
    (u4 u2 q : Int) (x y : Vec6)
    (e0 e2 e4 f0 f2 f4 o1 o3 o5 p1 p3 p5 : Int) :
    omega6 u4 u2 x y = -omega6 u4 u2 y x ∧
    omega6 u4 u2 (P6 x) (P6 y) = -omega6 u4 u2 x y ∧
    omega6 u4 u2 ⟨e0, 0, e2, 0, e4, 0⟩ ⟨f0, 0, f2, 0, f4, 0⟩ = 0 ∧
    omega6 u4 u2 ⟨0, o1, 0, o3, 0, o5⟩ ⟨0, p1, 0, p3, 0, p5⟩ = 0 ∧
    omega6 u4 u2 (ode6Deriv u4 u2 q x) y + omega6 u4 u2 x (ode6Deriv u4 u2 q y) = 0 := by
  cases x; cases y
  simp only [omega6, P6, ode6Deriv]
  refine ⟨by grind, by grind, by grind, by grind, by grind⟩

/-! ## Section 4: Exact 8th-Order Symplectic Form, Commutation Criterion, and 4-Fold Witness (`N = 8`) -/

/-- `8`-component jet `(psi, psi', ..., psi^(7))` for an 8th-order ODE. -/
structure Vec8 where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int
  x4 : Int
  x5 : Int
  x6 : Int
  x7 : Int
  deriving DecidableEq

/-- Parity reflection `P_8(x0, ..., x7) = (x0, -x1, ..., -x7)`. -/
def P8 (v : Vec8) : Vec8 :=
  ⟨v.x0, -v.x1, v.x2, -v.x3, v.x4, -v.x5, v.x6, -v.x7⟩

/-- Negation in `Vec8`. -/
def neg8 (v : Vec8) : Vec8 :=
  ⟨-v.x0, -v.x1, -v.x2, -v.x3, -v.x4, -v.x5, -v.x6, -v.x7⟩

/-- Coordinate accessor `v_r` for `r : Fin 8`. -/
def vec8At (v : Vec8) (r : Fin 8) : Int :=
  match r.val with
  | 0 => v.x0
  | 1 => v.x1
  | 2 => v.x2
  | 3 => v.x3
  | 4 => v.x4
  | 5 => v.x5
  | 6 => v.x6
  | _ => v.x7

/-- Parity sign `(-1)^r` for `r : Fin 8`. -/
def paritySign8 (r : Fin 8) : Int :=
  if r.val % 2 = 0 then 1 else -1

/-- Linear combination of 4 vectors in `Vec8`. -/
def linComb8 (a b c d : Int) (v0 v1 v2 v3 : Vec8) : Vec8 :=
  ⟨a * v0.x0 + b * v1.x0 + c * v2.x0 + d * v3.x0,
   a * v0.x1 + b * v1.x1 + c * v2.x1 + d * v3.x1,
   a * v0.x2 + b * v1.x2 + c * v2.x2 + d * v3.x2,
   a * v0.x3 + b * v1.x3 + c * v2.x3 + d * v3.x3,
   a * v0.x4 + b * v1.x4 + c * v2.x4 + d * v3.x4,
   a * v0.x5 + b * v1.x5 + c * v2.x5 + d * v3.x5,
   a * v0.x6 + b * v1.x6 + c * v2.x6 + d * v3.x6,
   a * v0.x7 + b * v1.x7 + c * v2.x7 + d * v3.x7⟩

/-- Companion-matrix derivative along `psi^(8) + u6 psi^(6) + u4 psi^(4) + u2 psi'' + q psi = 0`. -/
def ode8Deriv (u6 u4 u2 q : Int) (x : Vec8) : Vec8 :=
  ⟨x.x1, x.x2, x.x3, x.x4, x.x5, x.x6, x.x7, -q * x.x0 - u2 * x.x2 - u4 * x.x4 - u6 * x.x6⟩

/-- Anti-diagonal skew block of order `k` with weight `c`: nonzero on `i + j = 2k - 1`. -/
def skewBlock (k : Nat) (c : Int) (i j : Nat) : Int :=
  if i + j = 2 * k - 1 then
    if i < k then (if i % 2 = 0 then c else -c)
    else (if j % 2 = 0 then -c else c)
  else 0

private theorem skewBlock_antisym (k : Nat) (hk : 1 ≤ k) (c : Int) (i j : Nat) :
    skewBlock k c i j + skewBlock k c j i = 0 := by
  unfold skewBlock
  by_cases hsum : i + j = 2 * k - 1
  · have hsum' : j + i = 2 * k - 1 := by omega
    simp only [hsum, hsum', ↓reduceIte]
    by_cases hi : i < k
    · have hj : ¬ j < k := by omega
      simp only [hi, hj, ↓reduceIte]
      by_cases hp : i % 2 = 0 <;> simp [hp] <;> omega
    · have hj : j < k := by omega
      simp only [hi, hj, ↓reduceIte]
      by_cases hp : j % 2 = 0 <;> simp [hp] <;> omega
  · have hsum' : ¬ j + i = 2 * k - 1 := by omega
    simp [hsum, hsum']

/-- Exact `8 x 8` Lagrange bilinear concomitant `J_8(u6, u4, u2)`. -/
def lagrangeJ8 (u6 u4 u2 : Int) (i j : Fin 8) : Int :=
  skewBlock 4 1 i.val j.val +
  skewBlock 3 u6 i.val j.val +
  skewBlock 2 u4 i.val j.val +
  skewBlock 1 u2 i.val j.val

/-- Canonical symplectic pairing `omega_8(u6, u4, u2; x, y) = x^T J_8 y`. -/
def omega8 (u6 u4 u2 : Int) (x y : Vec8) : Int :=
  ((x.x0 * y.x7 - x.x7 * y.x0)
   - (x.x1 * y.x6 - x.x6 * y.x1)
   + (x.x2 * y.x5 - x.x5 * y.x2)
   - (x.x3 * y.x4 - x.x4 * y.x3))
  + u6 * ((x.x0 * y.x5 - x.x5 * y.x0) - (x.x1 * y.x4 - x.x4 * y.x1) + (x.x2 * y.x3 - x.x3 * y.x2))
  + u4 * ((x.x0 * y.x3 - x.x3 * y.x0) - (x.x1 * y.x2 - x.x2 * y.x1))
  + u2 * (x.x0 * y.x1 - x.x1 * y.x0)

/-- Explicit `8 x 8` bilinear sum `x^T J_8(u6, u4, u2) y`. -/
def bilinLagrangeJ8 (u6 u4 u2 : Int) (x y : Vec8) : Int :=
  let rowSum (i : Fin 8) : Int :=
    vec8At x i * (
      lagrangeJ8 u6 u4 u2 i ⟨0, by omega⟩ * vec8At y ⟨0, by omega⟩ +
      lagrangeJ8 u6 u4 u2 i ⟨1, by omega⟩ * vec8At y ⟨1, by omega⟩ +
      lagrangeJ8 u6 u4 u2 i ⟨2, by omega⟩ * vec8At y ⟨2, by omega⟩ +
      lagrangeJ8 u6 u4 u2 i ⟨3, by omega⟩ * vec8At y ⟨3, by omega⟩ +
      lagrangeJ8 u6 u4 u2 i ⟨4, by omega⟩ * vec8At y ⟨4, by omega⟩ +
      lagrangeJ8 u6 u4 u2 i ⟨5, by omega⟩ * vec8At y ⟨5, by omega⟩ +
      lagrangeJ8 u6 u4 u2 i ⟨6, by omega⟩ * vec8At y ⟨6, by omega⟩ +
      lagrangeJ8 u6 u4 u2 i ⟨7, by omega⟩ * vec8At y ⟨7, by omega⟩)
  rowSum ⟨0, by omega⟩ + rowSum ⟨1, by omega⟩ + rowSum ⟨2, by omega⟩ + rowSum ⟨3, by omega⟩ +
  rowSum ⟨4, by omega⟩ + rowSum ⟨5, by omega⟩ + rowSum ⟨6, by omega⟩ + rowSum ⟨7, by omega⟩

/-- Theorem 11: Exact 8th-order Lagrange bilinear concomitant `J_8` skew-symmetry
    (`J_8^T = -J_8`), parity anti-invariance (`P_8^T J_8 P_8 = -J_8`), explicit matrix-pairing
    bridge `x^T J_8 y = omega_8(x, y)`, Lagrangian vanishing on `E_even` and `E_odd`, and
    exact ODE conservation along `psi^(8) + u6 psi^(6) + u4 psi^(4) + u2 psi'' + q psi = 0`. -/
theorem n8_symplectic_form_skew_parity_and_conserved
    (u6 u4 u2 q : Int) (i j : Fin 8) (x y : Vec8)
    (e0 e2 e4 e6 f0 f2 f4 f6 o1 o3 o5 o7 p1 p3 p5 p7 : Int) :
    lagrangeJ8 u6 u4 u2 i j + lagrangeJ8 u6 u4 u2 j i = 0 ∧
    paritySign8 i * lagrangeJ8 u6 u4 u2 i j * paritySign8 j = -lagrangeJ8 u6 u4 u2 i j ∧
    bilinLagrangeJ8 u6 u4 u2 x y = omega8 u6 u4 u2 x y ∧
    omega8 u6 u4 u2 x y = -omega8 u6 u4 u2 y x ∧
    omega8 u6 u4 u2 (P8 x) (P8 y) = -omega8 u6 u4 u2 x y ∧
    omega8 u6 u4 u2 ⟨e0, 0, e2, 0, e4, 0, e6, 0⟩ ⟨f0, 0, f2, 0, f4, 0, f6, 0⟩ = 0 ∧
    omega8 u6 u4 u2 ⟨0, o1, 0, o3, 0, o5, 0, o7⟩ ⟨0, p1, 0, p3, 0, p5, 0, p7⟩ = 0 ∧
    omega8 u6 u4 u2 (ode8Deriv u6 u4 u2 q x) y + omega8 u6 u4 u2 x (ode8Deriv u6 u4 u2 q y) = 0 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold lagrangeJ8
    have h4 := skewBlock_antisym 4 (by decide) 1 i.val j.val
    have h3 := skewBlock_antisym 3 (by decide) u6 i.val j.val
    have h2 := skewBlock_antisym 2 (by decide) u4 i.val j.val
    have h1 := skewBlock_antisym 1 (by decide) u2 i.val j.val
    omega
  · unfold lagrangeJ8 paritySign8 skewBlock
    by_cases hi : i.val % 2 = 0 <;> by_cases hj : j.val % 2 = 0
    · have h4 : ¬ (i.val + j.val = 7) := by omega
      have h3 : ¬ (i.val + j.val = 5) := by omega
      have h2 : ¬ (i.val + j.val = 3) := by omega
      have h1 : ¬ (i.val + j.val = 1) := by omega
      simp only [hi, hj, h4, h3, h2, h1, ↓reduceIte]; omega
    · simp only [hi, hj, ↓reduceIte]; grind
    · simp only [hi, hj, ↓reduceIte]; grind
    · have h4 : ¬ (i.val + j.val = 7) := by omega
      have h3 : ¬ (i.val + j.val = 5) := by omega
      have h2 : ¬ (i.val + j.val = 3) := by omega
      have h1 : ¬ (i.val + j.val = 1) := by omega
      simp only [hi, hj, h4, h3, h2, h1, ↓reduceIte]; omega
  · cases x; cases y
    simp only [bilinLagrangeJ8, lagrangeJ8, skewBlock, vec8At, omega8]
    grind
  · cases x; cases y; simp only [omega8]; grind
  · cases x; cases y; simp only [omega8, P8]; grind
  · simp only [omega8]; grind
  · simp only [omega8]; grind
  · cases x; cases y; simp only [omega8, ode8Deriv]; grind

/-- Euclidean inner product on `Vec8`. -/
def dot8 (x y : Vec8) : Int :=
  x.x0 * y.x0 + x.x1 * y.x1 + x.x2 * y.x2 + x.x3 * y.x3 +
  x.x4 * y.x4 + x.x5 * y.x5 + x.x6 * y.x6 + x.x7 * y.x7

/-- Explicit `8 x 8` outer-product matrix `Pi_8 = U U^T` for 4 columns `U = [v0, v1, v2, v3]`. -/
def proj8 (v0 v1 v2 v3 : Vec8) (r c : Fin 8) : Int :=
  vec8At v0 r * vec8At v0 c + vec8At v1 r * vec8At v1 c +
  vec8At v2 r * vec8At v2 c + vec8At v3 r * vec8At v3 c

/-- Parity-conjugated `8 x 8` matrix `(P_8 M P_8)_{rc}`. -/
def conjP8 (M : Fin 8 → Fin 8 → Int) (r c : Fin 8) : Int :=
  paritySign8 r * M r c * paritySign8 c

/-- Gauge-invariant `4 x 4` parity-commutation block `B_8 = M_e M_o^T` for `N = 8`. -/
def commBlock8 (v0 v1 v2 v3 : Vec8) (i j : Fin 4) : Int :=
  proj8 v0 v1 v2 v3 ⟨2 * i.val, by omega⟩ ⟨2 * j.val + 1, by omega⟩

/-- Theorem 12: Exact `N = 8` gauge-invariant parity commutation criterion:
      (i) `P_8 Pi_8 P_8 = Pi_8 <-> B_8 = M_e M_o^T = 0`;
     (ii) `O(4)` / scaled-orthogonal (`Q Q^T = s I_4`) gauge invariance `B_8(U Q) = s B_8(U)`;
    (iii) Orthonormal converse (`U^T U = s I_4` and `B_8 = 0` imply `s (P_8 U) = U (U^T P_8 U)`,
          so `P_8(span U) <= span U`);
     (iv) Genuine Lagrangian `2 even + 2 odd` 4-fold degeneracy witness in `LGr(4, 8)` for
          arbitrary parameters `(u6, u4, u2)`. -/
theorem n8_gauge_invariant_commutation_criterion_and_lagrangian_witness
    (v0 v1 v2 v3 : Vec8) (u6 u4 u2 : Int) :
    ((∀ r c : Fin 8, conjP8 (proj8 v0 v1 v2 v3) r c = proj8 v0 v1 v2 v3 r c) ↔
     (∀ i j : Fin 4, commBlock8 v0 v1 v2 v3 i j = 0)) ∧
    (∀ (Q : Fin 4 → Fin 4 → Int) (s : Int),
      (∀ a b : Fin 4,
        Q a 0 * Q b 0 + Q a 1 * Q b 1 + Q a 2 * Q b 2 + Q a 3 * Q b 3 = if a = b then s else 0) →
      let w0 := linComb8 (Q 0 0) (Q 1 0) (Q 2 0) (Q 3 0) v0 v1 v2 v3
      let w1 := linComb8 (Q 0 1) (Q 1 1) (Q 2 1) (Q 3 1) v0 v1 v2 v3
      let w2 := linComb8 (Q 0 2) (Q 1 2) (Q 2 2) (Q 3 2) v0 v1 v2 v3
      let w3 := linComb8 (Q 0 3) (Q 1 3) (Q 2 3) (Q 3 3) v0 v1 v2 v3
      ∀ i j : Fin 4, commBlock8 w0 w1 w2 w3 i j = s * commBlock8 v0 v1 v2 v3 i j) ∧
    (∀ s : Int,
      dot8 v0 v0 = s → dot8 v1 v1 = s → dot8 v2 v2 = s → dot8 v3 v3 = s →
      dot8 v0 v1 = 0 → dot8 v0 v2 = 0 → dot8 v0 v3 = 0 →
      dot8 v1 v2 = 0 → dot8 v1 v3 = 0 → dot8 v2 v3 = 0 →
      (∀ i j : Fin 4, commBlock8 v0 v1 v2 v3 i j = 0) →
      ∀ r : Fin 8,
        vec8At v0 r * dot8 v0 (P8 v0) + vec8At v1 r * dot8 v1 (P8 v0) +
          vec8At v2 r * dot8 v2 (P8 v0) + vec8At v3 r * dot8 v3 (P8 v0) = s * vec8At (P8 v0) r ∧
        vec8At v0 r * dot8 v0 (P8 v1) + vec8At v1 r * dot8 v1 (P8 v1) +
          vec8At v2 r * dot8 v2 (P8 v1) + vec8At v3 r * dot8 v3 (P8 v1) = s * vec8At (P8 v1) r ∧
        vec8At v0 r * dot8 v0 (P8 v2) + vec8At v1 r * dot8 v1 (P8 v2) +
          vec8At v2 r * dot8 v2 (P8 v2) + vec8At v3 r * dot8 v3 (P8 v2) = s * vec8At (P8 v2) r ∧
        vec8At v0 r * dot8 v0 (P8 v3) + vec8At v1 r * dot8 v1 (P8 v3) +
          vec8At v2 r * dot8 v2 (P8 v3) + vec8At v3 r * dot8 v3 (P8 v3) = s * vec8At (P8 v3) r) ∧
    (let e0 : Vec8 := ⟨1, 0, 0, 0, 0, 0, 0, 0⟩
     let e2 : Vec8 := ⟨0, 0, 1, 0, 0, 0, 0, 0⟩
     let o1 : Vec8 := ⟨0, 1, 0, 0, 0, -u4, 0, u6 * u4 - u2⟩
     let o3 : Vec8 := ⟨0, 0, 0, 1, 0, -u6, 0, u6 * u6 - u4⟩
     (∀ a b c d : Int, linComb8 a b c d e0 e2 o1 o3 = ⟨0, 0, 0, 0, 0, 0, 0, 0⟩ →
       a = 0 ∧ b = 0 ∧ c = 0 ∧ d = 0) ∧
     P8 e0 = e0 ∧ P8 e2 = e2 ∧ P8 o1 = neg8 o1 ∧ P8 o3 = neg8 o3 ∧
     (∀ i j : Fin 4, commBlock8 e0 e2 o1 o3 i j = 0) ∧
     omega8 u6 u4 u2 e0 e2 = 0 ∧ omega8 u6 u4 u2 e0 o1 = 0 ∧ omega8 u6 u4 u2 e0 o3 = 0 ∧
     omega8 u6 u4 u2 e2 o1 = 0 ∧ omega8 u6 u4 u2 e2 o3 = 0 ∧ omega8 u6 u4 u2 o1 o3 = 0) := by
  have heq : (∀ r c : Fin 8, conjP8 (proj8 v0 v1 v2 v3) r c = proj8 v0 v1 v2 v3 r c) ↔
      (∀ i j : Fin 4, commBlock8 v0 v1 v2 v3 i j = 0) := by
    constructor
    · intro h i j
      have hij := h ⟨2 * i.val, by omega⟩ ⟨2 * j.val + 1, by omega⟩
      unfold commBlock8
      unfold conjP8 paritySign8 at hij
      have he : (2 * i.val) % 2 = 0 := by omega
      have ho : (2 * j.val + 1) % 2 ≠ 0 := by omega
      simp only [he, ho, ↓reduceIte] at hij
      omega
    · intro hB r c
      unfold conjP8 paritySign8
      by_cases hr : r.val % 2 = 0 <;> by_cases hc : c.val % 2 = 0
      · simp only [hr, hc, ↓reduceIte]; grind
      · simp only [hr, hc, ↓reduceIte]
        have h0 := hB ⟨r.val / 2, by omega⟩ ⟨c.val / 2, by omega⟩
        unfold commBlock8 at h0
        have hr' : (⟨2 * (r.val / 2), by omega⟩ : Fin 8) = r := by apply Fin.ext; dsimp; omega
        have hc' : (⟨2 * (c.val / 2) + 1, by omega⟩ : Fin 8) = c := by apply Fin.ext; dsimp; omega
        rw [hr', hc'] at h0
        omega
      · simp only [hr, hc, ↓reduceIte]
        have h0 := hB ⟨c.val / 2, by omega⟩ ⟨r.val / 2, by omega⟩
        unfold commBlock8 at h0
        have hr' : (⟨2 * (r.val / 2) + 1, by omega⟩ : Fin 8) = r := by apply Fin.ext; dsimp; omega
        have hc' : (⟨2 * (c.val / 2), by omega⟩ : Fin 8) = c := by apply Fin.ext; dsimp; omega
        rw [hc', hr'] at h0
        have hsym : proj8 v0 v1 v2 v3 r c = proj8 v0 v1 v2 v3 c r := by unfold proj8; grind
        omega
      · simp only [hr, hc, ↓reduceIte]; grind
  refine ⟨heq, ?_, ?_, ?_⟩
  · intro Q s hQ
    dsimp only
    have h00 := hQ 0 0; have h11 := hQ 1 1; have h22 := hQ 2 2; have h33 := hQ 3 3
    have h01 := hQ 0 1; have h02 := hQ 0 2; have h03 := hQ 0 3
    have h12 := hQ 1 2; have h13 := hQ 1 3; have h23 := hQ 2 3
    simp only [↓reduceIte] at h00 h11 h22 h33
    have n01 : (0 : Fin 4) ≠ 1 := by decide
    have n02 : (0 : Fin 4) ≠ 2 := by decide
    have n03 : (0 : Fin 4) ≠ 3 := by decide
    have n12 : (1 : Fin 4) ≠ 2 := by decide
    have n13 : (1 : Fin 4) ≠ 3 := by decide
    have n23 : (2 : Fin 4) ≠ 3 := by decide
    simp only [n01, n02, n03, n12, n13, n23, ↓reduceIte] at h01 h02 h03 h12 h13 h23
    intro i j
    have hvec : ∀ (k : Fin 8) (q0 q1 q2 q3 : Int),
        vec8At (linComb8 q0 q1 q2 q3 v0 v1 v2 v3) k =
          q0 * vec8At v0 k + q1 * vec8At v1 k + q2 * vec8At v2 k + q3 * vec8At v3 k := by
      intro k q0 q1 q2 q3
      rcases k with ⟨kv, hkv⟩
      cases v0; cases v1; cases v2; cases v3
      match kv, hkv with
      | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _ => rfl
    unfold commBlock8 proj8
    rw [hvec ⟨2 * i.val, by omega⟩, hvec ⟨2 * j.val + 1, by omega⟩,
        hvec ⟨2 * i.val, by omega⟩, hvec ⟨2 * j.val + 1, by omega⟩,
        hvec ⟨2 * i.val, by omega⟩, hvec ⟨2 * j.val + 1, by omega⟩,
        hvec ⟨2 * i.val, by omega⟩, hvec ⟨2 * j.val + 1, by omega⟩]
    let a0 := vec8At v0 ⟨2 * i.val, by omega⟩
    let a1 := vec8At v1 ⟨2 * i.val, by omega⟩
    let a2 := vec8At v2 ⟨2 * i.val, by omega⟩
    let a3 := vec8At v3 ⟨2 * i.val, by omega⟩
    let b0 := vec8At v0 ⟨2 * j.val + 1, by omega⟩
    let b1 := vec8At v1 ⟨2 * j.val + 1, by omega⟩
    let b2 := vec8At v2 ⟨2 * j.val + 1, by omega⟩
    let b3 := vec8At v3 ⟨2 * j.val + 1, by omega⟩
    have hexp :
        (Q 0 0 * a0 + Q 1 0 * a1 + Q 2 0 * a2 + Q 3 0 * a3) * (Q 0 0 * b0 + Q 1 0 * b1 + Q 2 0 * b2 + Q 3 0 * b3) +
        (Q 0 1 * a0 + Q 1 1 * a1 + Q 2 1 * a2 + Q 3 1 * a3) * (Q 0 1 * b0 + Q 1 1 * b1 + Q 2 1 * b2 + Q 3 1 * b3) +
        (Q 0 2 * a0 + Q 1 2 * a1 + Q 2 2 * a2 + Q 3 2 * a3) * (Q 0 2 * b0 + Q 1 2 * b1 + Q 2 2 * b2 + Q 3 2 * b3) +
        (Q 0 3 * a0 + Q 1 3 * a1 + Q 2 3 * a2 + Q 3 3 * a3) * (Q 0 3 * b0 + Q 1 3 * b1 + Q 2 3 * b2 + Q 3 3 * b3) =
        (Q 0 0 * Q 0 0 + Q 0 1 * Q 0 1 + Q 0 2 * Q 0 2 + Q 0 3 * Q 0 3) * (a0 * b0) +
        (Q 1 0 * Q 1 0 + Q 1 1 * Q 1 1 + Q 1 2 * Q 1 2 + Q 1 3 * Q 1 3) * (a1 * b1) +
        (Q 2 0 * Q 2 0 + Q 2 1 * Q 2 1 + Q 2 2 * Q 2 2 + Q 2 3 * Q 2 3) * (a2 * b2) +
        (Q 3 0 * Q 3 0 + Q 3 1 * Q 3 1 + Q 3 2 * Q 3 2 + Q 3 3 * Q 3 3) * (a3 * b3) +
        (Q 0 0 * Q 1 0 + Q 0 1 * Q 1 1 + Q 0 2 * Q 1 2 + Q 0 3 * Q 1 3) * (a0 * b1 + a1 * b0) +
        (Q 0 0 * Q 2 0 + Q 0 1 * Q 2 1 + Q 0 2 * Q 2 2 + Q 0 3 * Q 2 3) * (a0 * b2 + a2 * b0) +
        (Q 0 0 * Q 3 0 + Q 0 1 * Q 3 1 + Q 0 2 * Q 3 2 + Q 0 3 * Q 3 3) * (a0 * b3 + a3 * b0) +
        (Q 1 0 * Q 2 0 + Q 1 1 * Q 2 1 + Q 1 2 * Q 2 2 + Q 1 3 * Q 2 3) * (a1 * b2 + a2 * b1) +
        (Q 1 0 * Q 3 0 + Q 1 1 * Q 3 1 + Q 1 2 * Q 3 2 + Q 1 3 * Q 3 3) * (a1 * b3 + a3 * b1) +
        (Q 2 0 * Q 3 0 + Q 2 1 * Q 3 1 + Q 2 2 * Q 3 2 + Q 2 3 * Q 3 3) * (a2 * b3 + a3 * b2) := by
      grind
    change _ = s * (a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3)
    rw [hexp, h00, h11, h22, h33, h01, h02, h03, h12, h13, h23]
    grind
  · intro s h00 h11 h22 h33 h01 h02 h03 h12 h13 h23 hB r
    have hcomm := heq.mpr hB
    have hstep : ∀ x : Vec8,
        vec8At v0 r * dot8 v0 (P8 x) + vec8At v1 r * dot8 v1 (P8 x) +
          vec8At v2 r * dot8 v2 (P8 x) + vec8At v3 r * dot8 v3 (P8 x) =
        paritySign8 r * (vec8At v0 r * dot8 v0 x + vec8At v1 r * dot8 v1 x +
          vec8At v2 r * dot8 v2 x + vec8At v3 r * dot8 v3 x) := by
      intro x
      have hc0 := hcomm r ⟨0, by omega⟩
      have hc1 := hcomm r ⟨1, by omega⟩
      have hc2 := hcomm r ⟨2, by omega⟩
      have hc3 := hcomm r ⟨3, by omega⟩
      have hc4 := hcomm r ⟨4, by omega⟩
      have hc5 := hcomm r ⟨5, by omega⟩
      have hc6 := hcomm r ⟨6, by omega⟩
      have hc7 := hcomm r ⟨7, by omega⟩
      unfold conjP8 proj8 paritySign8 at hc0 hc1 hc2 hc3 hc4 hc5 hc6 hc7
      simp only [↓reduceIte] at hc0 hc1 hc2 hc3 hc4 hc5 hc6 hc7
      unfold dot8 P8 paritySign8
      rcases r with ⟨rv, hrv⟩
      cases v0; cases v1; cases v2; cases v3; cases x
      match rv, hrv with
      | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _ =>
        simp only [vec8At] at hc0 hc1 hc2 hc3 hc4 hc5 hc6 hc7 ⊢
        grind
    have hp8 : ∀ x : Vec8, paritySign8 r * vec8At x r = vec8At (P8 x) r := by
      intro x
      rcases r with ⟨rv, hrv⟩
      cases x
      match rv, hrv with
      | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _ =>
        simp only [paritySign8, vec8At, P8]; grind
    have h10 : dot8 v1 v0 = 0 := by cases v0; cases v1; unfold dot8 at h01 ⊢; grind
    have h20 : dot8 v2 v0 = 0 := by cases v0; cases v2; unfold dot8 at h02 ⊢; grind
    have h30 : dot8 v3 v0 = 0 := by cases v0; cases v3; unfold dot8 at h03 ⊢; grind
    have h21 : dot8 v2 v1 = 0 := by cases v1; cases v2; unfold dot8 at h12 ⊢; grind
    have h31 : dot8 v3 v1 = 0 := by cases v1; cases v3; unfold dot8 at h13 ⊢; grind
    have h32 : dot8 v3 v2 = 0 := by cases v2; cases v3; unfold dot8 at h23 ⊢; grind
    refine ⟨?_, ?_, ?_, ?_⟩
    · rw [hstep v0, h00, h10, h20, h30, ← hp8 v0]; grind
    · rw [hstep v1, h01, h11, h21, h31, ← hp8 v1]; grind
    · rw [hstep v2, h02, h12, h22, h32, ← hp8 v2]; grind
    · rw [hstep v3, h03, h13, h23, h33, ← hp8 v3]; grind
  · dsimp only
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro a b c d h
      simp only [linComb8] at h
      injection h with h0 h1 h2 h3 _ _ _ _
      omega
    · simp only [P8]; rfl
    · simp only [P8]; rfl
    · simp only [P8, neg8]; grind
    · simp only [P8, neg8]; grind
    · intro i j
      unfold commBlock8 proj8
      rcases i with ⟨iv, hiv⟩; rcases j with ⟨jv, hjv⟩
      match iv, hiv, jv, hjv with
      | 0, _, 0, _ | 0, _, 1, _ | 0, _, 2, _ | 0, _, 3, _
      | 1, _, 0, _ | 1, _, 1, _ | 1, _, 2, _ | 1, _, 3, _
      | 2, _, 0, _ | 2, _, 1, _ | 2, _, 2, _ | 2, _, 3, _
      | 3, _, 0, _ | 3, _, 1, _ | 3, _, 2, _ | 3, _, 3, _ =>
        simp only [vec8At]; grind
    · simp only [omega8]; grind
    · simp only [omega8]; grind
    · simp only [omega8]; grind
    · simp only [omega8]; grind
    · simp only [omega8]; grind
    · simp only [omega8]; grind

/-! ## Section 5: Exact `*-Ring` Zero-Tunneling Localization Skeletons (`CInt = Z[i]`) -/

/-- Exact Gaussian integers `re + im * i` for axiom-free complex algebraic identities. -/
structure CInt where
  re : Int
  im : Int
  deriving DecidableEq

namespace CInt

def zero : CInt := ⟨0, 0⟩
def one : CInt := ⟨1, 0⟩
def imag : CInt := ⟨0, 1⟩
def add (a b : CInt) : CInt := ⟨a.re + b.re, a.im + b.im⟩
def neg (a : CInt) : CInt := ⟨-a.re, -a.im⟩
def sub (a b : CInt) : CInt := ⟨a.re - b.re, a.im - b.im⟩
def mul (a b : CInt) : CInt := ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩
def conj (a : CInt) : CInt := ⟨a.re, -a.im⟩

def pow (a : CInt) : Nat → CInt
  | 0 => one
  | k + 1 => mul a (pow a k)

theorem mk_eq {a1 a2 b1 b2 : Int} (h1 : a1 = b1) (h2 : a2 = b2) :
    CInt.mk a1 a2 = CInt.mk b1 b2 := by
  subst h1; subst h2; rfl

theorem mul_add (a b c : CInt) : mul a (add b c) = add (mul a b) (mul a c) := by
  cases a; cases b; cases c; simp only [mul, add]; exact mk_eq (by grind) (by grind)

theorem mul_sub (a b c : CInt) : mul a (sub b c) = sub (mul a b) (mul a c) := by
  cases a; cases b; cases c; simp only [mul, sub]; exact mk_eq (by grind) (by grind)

theorem mul_assoc (a b c : CInt) : mul (mul a b) c = mul a (mul b c) := by
  cases a; cases b; cases c; simp only [mul]; exact mk_eq (by grind) (by grind)

theorem one_mul (a : CInt) : mul one a = a := by
  cases a; simp only [mul, one]; exact mk_eq (by grind) (by grind)

theorem add_neg_eq_sub (a b : CInt) : add a (neg b) = sub a b := by
  cases a; cases b; simp only [add, neg, sub]; exact mk_eq (by omega) (by omega)

theorem sub_neg_eq_add (a b : CInt) : sub a (neg b) = add a b := by
  cases a; cases b; simp only [add, neg, sub]; exact mk_eq (by omega) (by omega)

end CInt

/-- Pointwise state operations on `alpha -> CInt`. -/
def stateAdd {α : Type} (f g : α → CInt) (x : α) : CInt := CInt.add (f x) (g x)
def stateSub {α : Type} (f g : α → CInt) (x : α) : CInt := CInt.sub (f x) (g x)
def stateScale {α : Type} (c : CInt) (f : α → CInt) (x : α) : CInt := CInt.mul c (f x)

/-- Theorem 13: Algebraic `*-ring` skeleton of chiral zero-tunneling eigenstates (`N = 4`).
    If linear operators `H, P` obey `H psi_+ = E psi_+`, `H psi_- = E psi_-`, `P psi_+ = psi_+`,
    and `P psi_- = -psi_-`, then the unnormalized sums `psi_L = psi_+ + psi_-` and
    `psi_R = psi_+ - psi_-` are exact eigenstates of `H` with eigenvalue `E` exchanged by `P`. -/
theorem chiral_superposition_exact_eigenstates {α : Type}
    (H P : (α → CInt) → (α → CInt)) (E : CInt) (psiP psiM : α → CInt)
    (hHadd : ∀ f g x, H (stateAdd f g) x = CInt.add (H f x) (H g x))
    (hHsub : ∀ f g x, H (stateSub f g) x = CInt.sub (H f x) (H g x))
    (hPadd : ∀ f g x, P (stateAdd f g) x = CInt.add (P f x) (P g x))
    (hPsub : ∀ f g x, P (stateSub f g) x = CInt.sub (P f x) (P g x))
    (hEp : ∀ x, H psiP x = CInt.mul E (psiP x))
    (hEm : ∀ x, H psiM x = CInt.mul E (psiM x))
    (hPp : ∀ x, P psiP x = psiP x)
    (hPm : ∀ x, P psiM x = CInt.neg (psiM x)) :
    let psiL := stateAdd psiP psiM
    let psiR := stateSub psiP psiM
    (∀ x, H psiL x = CInt.mul E (psiL x)) ∧
    (∀ x, H psiR x = CInt.mul E (psiR x)) ∧
    (∀ x, P psiL x = psiR x) ∧
    (∀ x, P psiR x = psiL x) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro x; rw [hHadd, hEp, hEm, ← CInt.mul_add]; rfl
  · intro x; rw [hHsub, hEp, hEm, ← CInt.mul_sub]; rfl
  · intro x; rw [hPadd, hPp, hPm, CInt.add_neg_eq_sub]; rfl
  · intro x; rw [hPsub, hPp, hPm, CInt.sub_neg_eq_add]; rfl

/-- Theorem 14: Algebraic sesquilinear phase-cancellation identity behind stationary localization.
    Whenever a scalar phase `u` obeys `conj(u) * u = 1`, any sesquilinear pairing satisfies
    `<u * psi, A (u * psi)> = <psi, A psi>` identically. -/
theorem zero_tunneling_exact_time_invariance {α : Type}
    (inner : (α → CInt) → (α → CInt) → CInt)
    (A : (α → CInt) → (α → CInt))
    (hAscale : ∀ c f, A (stateScale c f) = stateScale c (A f))
    (hSesqui : ∀ c d f g, inner (stateScale c f) (stateScale d g) =
                 CInt.mul (CInt.conj c) (CInt.mul d (inner f g)))
    (u : CInt) (hu : CInt.mul (CInt.conj u) u = CInt.one)
    (psiL : α → CInt) :
    inner (stateScale u psiL) (A (stateScale u psiL)) = inner psiL (A psiL) := by
  rw [hAscale, hSesqui, ← CInt.mul_assoc, hu, CInt.one_mul]

/-- Theorem 15: Algebraic `*-ring` localization skeletons for `N = 6` (`2 even + 1 odd` triplet)
    and `N = 8` (`2 even + 2 odd` quadruple-well pair of chiral doublets). -/
theorem triple_and_quadruple_well_stationary_localization {α : Type}
    (H P : (α → CInt) → (α → CInt)) (E : CInt)
    (psiE0 psiE1 psiO0 psiO1 : α → CInt)
    (hHadd : ∀ f g x, H (stateAdd f g) x = CInt.add (H f x) (H g x))
    (hHsub : ∀ f g x, H (stateSub f g) x = CInt.sub (H f x) (H g x))
    (hPadd : ∀ f g x, P (stateAdd f g) x = CInt.add (P f x) (P g x))
    (hPsub : ∀ f g x, P (stateSub f g) x = CInt.sub (P f x) (P g x))
    (hEe0 : ∀ x, H psiE0 x = CInt.mul E (psiE0 x))
    (hEe1 : ∀ x, H psiE1 x = CInt.mul E (psiE1 x))
    (hEo0 : ∀ x, H psiO0 x = CInt.mul E (psiO0 x))
    (hEo1 : ∀ x, H psiO1 x = CInt.mul E (psiO1 x))
    (hPe0 : ∀ x, P psiE0 x = psiE0 x)
    (hPe1 : ∀ x, P psiE1 x = psiE1 x)
    (hPo0 : ∀ x, P psiO0 x = CInt.neg (psiO0 x))
    (hPo1 : ∀ x, P psiO1 x = CInt.neg (psiO1 x)) :
    let psiInL := stateAdd psiE0 psiO0
    let psiInR := stateSub psiE0 psiO0
    let psiOutL := stateAdd psiE1 psiO1
    let psiOutR := stateSub psiE1 psiO1
    -- N = 6 triplet (psiE0 center + outer chiral pair psiOutL/psiOutR):
    ((∀ x, H psiE0 x = CInt.mul E (psiE0 x)) ∧
     (∀ x, H psiOutL x = CInt.mul E (psiOutL x)) ∧
     (∀ x, H psiOutR x = CInt.mul E (psiOutR x)) ∧
     (∀ x, P psiE0 x = psiE0 x) ∧
     (∀ x, P psiOutL x = psiOutR x)) ∧
    -- N = 8 quadruple (inner chiral pair psiInL/psiInR + outer chiral pair psiOutL/psiOutR):
    ((∀ x, H psiInL x = CInt.mul E (psiInL x)) ∧
     (∀ x, H psiInR x = CInt.mul E (psiInR x)) ∧
     (∀ x, P psiInL x = psiInR x) ∧
     (∀ x, P psiInR x = psiInL x) ∧
     (∀ x, P psiOutR x = psiOutL x)) := by
  have hIn := chiral_superposition_exact_eigenstates H P E psiE0 psiO0
    hHadd hHsub hPadd hPsub hEe0 hEo0 hPe0 hPo0
  have hOut := chiral_superposition_exact_eigenstates H P E psiE1 psiO1
    hHadd hHsub hPadd hPsub hEe1 hEo1 hPe1 hPo1
  exact ⟨⟨hEe0, hOut.1, hOut.2.1, hPe0, hOut.2.2.1⟩,
         ⟨hIn.1, hIn.2.1, hIn.2.2.1, hIn.2.2.2, hOut.2.2.2⟩⟩

/-! ## Section 6: Asymptotic Roots, `SU(4)` Toda Lax Curve & Symmetries, and Universal `4N` Chebyshev Laws -/

/-- Exact ring `Z[sqrt(3)]` for `N = 6` roots of unity. -/
structure ZSqrt3 where
  a : Int
  b : Int
  deriving DecidableEq

namespace ZSqrt3
def add (x y : ZSqrt3) : ZSqrt3 := ⟨x.a + y.a, x.b + y.b⟩
def sub (x y : ZSqrt3) : ZSqrt3 := ⟨x.a - y.a, x.b - y.b⟩
def mul (x y : ZSqrt3) : ZSqrt3 := ⟨x.a * y.a + 3 * x.b * y.b, x.a * y.b + x.b * y.a⟩
end ZSqrt3

/-- Exact complexified `Z[sqrt(3)][i]` for `2 * omega` roots of `omega^6 = 1`. -/
structure CZS3 where
  re : ZSqrt3
  im : ZSqrt3
  deriving DecidableEq

namespace CZS3
def mul (z w : CZS3) : CZS3 :=
  ⟨ZSqrt3.sub (ZSqrt3.mul z.re w.re) (ZSqrt3.mul z.im w.im),
   ZSqrt3.add (ZSqrt3.mul z.re w.im) (ZSqrt3.mul z.im w.re)⟩
def pow6 (z : CZS3) : CZS3 :=
  let z2 := mul z z
  let z3 := mul z2 z
  mul z3 z3
end CZS3

/-- Pairwise distinctness predicate on any decidable-equality list. -/
def allDistinct {α : Type} [BEq α] : List α → Bool
  | [] => true
  | a :: rest => !(rest.contains a) && allDistinct rest

/-- Theorem 16: Pairwise-distinct decaying-root counts for `N = 2, 4, 6`.
    In `(-1)^(N/2) omega^N + 1 = 0`:
      - `N = 2` (`omega^2 = 1`): 2 pairwise-distinct roots, `1` with `Re < 0`;
      - `N = 4` (`(sqrt(2) omega)^4 = -4`): 4 pairwise-distinct roots, `2` with `Re < 0`;
      - `N = 6` (`(2 omega)^6 = 64`): 6 pairwise-distinct roots, `3` with `Re < 0`. -/
theorem decaying_root_count_n2_n4_n6 :
    let r2 : List Int := [1, -1]
    let r4 : List CInt := [⟨1, 1⟩, ⟨1, -1⟩, ⟨-1, 1⟩, ⟨-1, -1⟩]
    let r6 : List CZS3 := [
      ⟨⟨2, 0⟩, ⟨0, 0⟩⟩, ⟨⟨-2, 0⟩, ⟨0, 0⟩⟩,
      ⟨⟨1, 0⟩, ⟨0, 1⟩⟩, ⟨⟨1, 0⟩, ⟨0, -1⟩⟩,
      ⟨⟨-1, 0⟩, ⟨0, 1⟩⟩, ⟨⟨-1, 0⟩, ⟨0, -1⟩⟩
    ]
    (allDistinct r2 = true ∧ r2.length = 2 ∧
     r2.all (fun x => x * x == 1) = true ∧ (r2.filter (fun x => x < 0)).length = 1) ∧
    (allDistinct r4 = true ∧ r4.length = 4 ∧
     r4.all (fun z => CInt.pow z 4 == ⟨-4, 0⟩) = true ∧ (r4.filter (fun z => z.re < 0)).length = 2) ∧
    (allDistinct r6 = true ∧ r6.length = 6 ∧
     r6.all (fun z => CZS3.pow6 z == ⟨⟨64, 0⟩, ⟨0, 0⟩⟩) = true ∧
     (r6.filter (fun z => z.re.a < 0)).length = 3) := by
  decide

private def intPow (y : Int) : Nat → Int
  | 0 => 1
  | k + 1 => y * intPow y k

private def altSign : Nat → Int
  | 0 => 1
  | m + 1 => -altSign m

private theorem intPow_two_mul_nonneg (y : Int) : ∀ m : Nat, 0 ≤ intPow y (2 * m)
  | 0 => by simp [intPow]
  | m + 1 => by
      have h2 : 2 * (m + 1) = (2 * m + 1) + 1 := by omega
      rw [h2]
      simp only [intPow]
      have hsq : 0 ≤ y * y := by
        rcases Int.le_total 0 y with h | h
        · exact Int.mul_nonneg h h
        · have hn : 0 ≤ -y := by omega
          have hnn := Int.mul_nonneg hn hn
          have heq : (-y) * (-y) = y * y := Int.neg_mul_neg y y
          omega
      have ih := intPow_two_mul_nonneg y m
      have hmul : y * (y * intPow y (2 * m)) = (y * y) * intPow y (2 * m) := (Int.mul_assoc y y _).symm
      rw [hmul]
      exact Int.mul_nonneg hsq ih

private theorem cInt_iy_pow_two_mul (y : Int) : ∀ m : Nat,
    CInt.pow ⟨0, y⟩ (2 * m) = ⟨altSign m * intPow y (2 * m), 0⟩
  | 0 => by simp [CInt.pow, CInt.one, altSign, intPow]
  | m + 1 => by
      have h2 : 2 * (m + 1) = (2 * m + 1) + 1 := by omega
      rw [h2]
      simp only [CInt.pow]
      rw [cInt_iy_pow_two_mul y m]
      simp only [CInt.mul, altSign, intPow]
      exact CInt.mk_eq (by grind) (by grind)

private theorem altSign_sq : ∀ m : Nat, altSign m * altSign m = 1
  | 0 => by simp [altSign]
  | m + 1 => by
      simp only [altSign]
      have ih := altSign_sq m
      grind

private theorem cInt_i_pow_two_mul_add_one : ∀ m : Nat,
    CInt.pow CInt.imag (2 * m + 1) = ⟨0, altSign m⟩
  | 0 => by simp [CInt.pow, CInt.imag, CInt.one, CInt.mul, altSign]
  | m + 1 => by
      have h2 : 2 * (m + 1) + 1 = (2 * m + 1) + 1 + 1 := by omega
      rw [h2]
      change CInt.mul CInt.imag (CInt.mul CInt.imag (CInt.pow CInt.imag (2 * m + 1))) = _
      rw [cInt_i_pow_two_mul_add_one m]
      simp only [CInt.imag, CInt.mul, altSign]
      exact CInt.mk_eq (by grind) (by grind)

/-- Theorem 17: Universal imaginary-axis dichotomy for the asymptotic characteristic equation
    `i^N omega^N + 1 = 0` across ALL orders `N >= 2`:
      (i) For EVERY even `N = 2m`, substituting `omega = i * y` into `(-1)^m omega^(2m) + 1`
          evaluates identically in `CInt` to `<y^(2m) + 1, 0>`, with `y^(2m) + 1 >= 1 > 0`
          (zero purely imaginary roots);
     (ii) For EVERY odd `N = 2m + 1`, substituting the purely imaginary oscillatory root
          `omega = +i` into `i * (-1)^m * omega^(2m+1) + 1` evaluates identically to `0`. -/
theorem even_no_imaginary_root_and_odd_purely_imaginary_root (m : Nat) (y : Int) :
    let evenEval := CInt.add (CInt.mul ⟨altSign m, 0⟩ (CInt.pow ⟨0, y⟩ (2 * m))) CInt.one
    let oddEval := CInt.add (CInt.mul ⟨0, altSign m⟩ (CInt.pow CInt.imag (2 * m + 1))) CInt.one
    evenEval = ⟨intPow y (2 * m) + 1, 0⟩ ∧
    intPow y (2 * m) + 1 ≥ 1 ∧
    oddEval = CInt.zero := by
  dsimp only
  have hnonneg := intPow_two_mul_nonneg y m
  have hsq := altSign_sq m
  refine ⟨?_, by omega, ?_⟩
  · rw [cInt_iy_pow_two_mul y m]
    simp only [CInt.add, CInt.mul, CInt.one]
    exact CInt.mk_eq (by grind) (by grind)
  · rw [cInt_i_pow_two_mul_add_one m]
    simp only [CInt.add, CInt.mul, CInt.one, CInt.zero]
    exact CInt.mk_eq (by grind) (by grind)

/-- Cleared `4 x 4` periodic Toda Lax characteristic polynomial `lam * det(x I - L_4(lam))`. -/
def toda4CharPolyCleared (x lam p1 p2 p3 p4 a1 a2 a3 a4 : Int) : Int :=
  det4
    ⟨lam * (x - p1), -a1, 0, -a4 * lam⟩
    ⟨-lam * a1, x - p2, -a2, 0⟩
    ⟨0, -a2, x - p3, -a3⟩
    ⟨-a4, 0, -a3, x - p4⟩

def toda4H2 (p1 p2 p3 p4 a1 a2 a3 a4 : Int) : Int :=
  a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4 -
  (p1 * p2 + p1 * p3 + p1 * p4 + p2 * p3 + p2 * p4 + p3 * p4)

def toda4H3 (p1 p2 p3 p4 a1 a2 a3 a4 : Int) : Int :=
  (p1 * p2 * p3 + p1 * p2 * p4 + p1 * p3 * p4 + p2 * p3 * p4) -
  (a1 * a1 * (p3 + p4) + a2 * a2 * (p4 + p1) + a3 * a3 * (p1 + p2) + a4 * a4 * (p2 + p3))

def toda4H4 (p1 p2 p3 p4 a1 a2 a3 a4 : Int) : Int :=
  p1 * p2 * p3 * p4 -
  p1 * p2 * (a3 * a3) - p2 * p3 * (a4 * a4) - p3 * p4 * (a1 * a1) - p4 * p1 * (a2 * a2) +
  (a1 * a1) * (a3 * a3) + (a2 * a2) * (a4 * a4)

/-- Theorem 18: Exact 4-particle periodic Toda (`SU(4)`) Baxter spectral-curve Lax identity.
    Whenever `p1 + p2 + p3 + p4 = 0`:
      `lam * det(x I - L_4(lam)) = lam * (x^4 - H_2 x^2 - H_3 x + H_4) - (lam^2 + 1) * a1 a2 a3 a4`. -/
theorem toda4_lax_spectral_curve_identity (x lam p1 p2 p3 p4 a1 a2 a3 a4 : Int)
    (hcm : p1 + p2 + p3 + p4 = 0) :
    toda4CharPolyCleared x lam p1 p2 p3 p4 a1 a2 a3 a4 =
      lam * (x * x * x * x - toda4H2 p1 p2 p3 p4 a1 a2 a3 a4 * (x * x)
             - toda4H3 p1 p2 p3 p4 a1 a2 a3 a4 * x
             + toda4H4 p1 p2 p3 p4 a1 a2 a3 a4)
      - (lam * lam + 1) * (a1 * a2 * a3 * a4) := by
  simp only [toda4CharPolyCleared, det4, det3, det2, toda4H2, toda4H3, toda4H4]
  grind

/-- Symbolic Jacobi `SU(4)` Toda quadratic and cubic Hamiltonians
    (with `ep = e^{y1}, em = e^{-y1}, c2 = cosh y2, s2 = sinh y2, c3 = cosh y3, s3 = sinh y3`,
    scaled by 2 on `H_2` to stay in `Int`). -/
def toda4JacobiTwoH2 (P1 P2 P3 ep em c2 c3 : Int) : Int :=
  P1 * P1 + P2 * P2 + P3 * P3 + 4 * ep * c3 + 4 * em * c2

def toda4JacobiH3 (P1 P2 P3 ep em s2 s3 : Int) : Int :=
  P1 * P2 * P3 + 2 * ep * s3 * P2 - 2 * em * s2 * P3

/-- Theorem 19: Exact `SU(4)` Jacobi decomposition, Lax-to-Jacobi Hamiltonian bridge, AND
    exact `H_2/H_3` reflection/exchange symmetries:
      (i) cyclic differences sum to `0`, `p1+p2+p3+p4 = 0`, Euclidean kinetic energy, and
          `8*(p1^3+p2^3+p3^3+p4^3) = 24 P1 P2 P3`;
     (ii) exact bridge from Theorem 18's Lax invariants `toda4H2`, `toda4H3` to the Jacobi
          forms `toda4JacobiTwoH2`, `toda4JacobiH3` under `a_1^2 = e^{y_1+y_3}`, etc.;
    (iii) `R_2: y_2 -> -y_2`, `R_3: y_3 -> -y_3`, and `S: (y_1, y_2, y_3) -> (-y_1, y_3, y_2)`
          each preserve `H_2` and invert `H_3 -> -H_3`;
     (iv) `C_4^2 = R_2 R_3: (y_2, y_3) -> (-y_2, -y_3)` preserves BOTH `H_2` and `H_3`. -/
theorem toda4_jacobi_decomposition_and_h3_symmetries
    (y1 y2 y3 P1 P2 P3 ep em c2 s2 c3 s3 a1 a2 a3 a4 : Int)
    (ha1 : a1 * a1 = ep * (c3 + s3))
    (ha2 : a2 * a2 = em * (c2 + s2))
    (ha3 : a3 * a3 = ep * (c3 - s3))
    (ha4 : a4 * a4 = em * (c2 - s2)) :
    let d1 := y1 + y3
    let d2 := -y1 + y2
    let d3 := y1 - y3
    let d4 := -y1 - y2
    let q1 := P1 + P2 + P3
    let q2 := -P1 + P2 - P3
    let q3 := P1 - P2 - P3
    let q4 := -P1 - P2 + P3
    (d1 + d2 + d3 + d4 = 0) ∧
    (q1 + q2 + q3 + q4 = 0) ∧
    (q1 * q1 + q2 * q2 + q3 * q3 + q4 * q4 = 4 * (P1 * P1 + P2 * P2 + P3 * P3)) ∧
    (q1 * q1 * q1 + q2 * q2 * q2 + q3 * q3 * q3 + q4 * q4 * q4 = 24 * P1 * P2 * P3) ∧
    -- Exact Lax-to-Jacobi bridge (homogeneity: q_j = 2 p_j, 2 a_j scales a_j^2 by 4):
    (toda4H2 q1 q2 q3 q4 (2 * a1) (2 * a2) (2 * a3) (2 * a4) =
      2 * toda4JacobiTwoH2 P1 P2 P3 ep em c2 c3) ∧
    (toda4H3 q1 q2 q3 q4 (2 * a1) (2 * a2) (2 * a3) (2 * a4) =
      8 * toda4JacobiH3 P1 P2 P3 ep em s2 s3) ∧
    -- R_2 (y_2 -> -y_2, P_2 -> -P_2, s2 -> -s2):
    toda4JacobiTwoH2 P1 (-P2) P3 ep em c2 c3 = toda4JacobiTwoH2 P1 P2 P3 ep em c2 c3 ∧
    toda4JacobiH3 P1 (-P2) P3 ep em (-s2) s3 = -toda4JacobiH3 P1 P2 P3 ep em s2 s3 ∧
    -- R_3 (y_3 -> -y_3, P_3 -> -P_3, s3 -> -s3):
    toda4JacobiTwoH2 P1 P2 (-P3) ep em c2 c3 = toda4JacobiTwoH2 P1 P2 P3 ep em c2 c3 ∧
    toda4JacobiH3 P1 P2 (-P3) ep em s2 (-s3) = -toda4JacobiH3 P1 P2 P3 ep em s2 s3 ∧
    -- S ((y_1, y_2, y_3) -> (-y_1, y_3, y_2), (P_1, P_2, P_3) -> (-P_1, P_3, P_2)):
    toda4JacobiTwoH2 (-P1) P3 P2 em ep c3 c2 = toda4JacobiTwoH2 P1 P2 P3 ep em c2 c3 ∧
    toda4JacobiH3 (-P1) P3 P2 em ep s3 s2 = -toda4JacobiH3 P1 P2 P3 ep em s2 s3 ∧
    -- C_4^2 = R_2 R_3 ((y_2, y_3) -> (-y_2, -y_3)):
    toda4JacobiTwoH2 P1 (-P2) (-P3) ep em c2 c3 = toda4JacobiTwoH2 P1 P2 P3 ep em c2 c3 ∧
    toda4JacobiH3 P1 (-P2) (-P3) ep em (-s2) (-s3) = toda4JacobiH3 P1 P2 P3 ep em s2 s3 := by
  dsimp only
  simp only [toda4H2, toda4H3, toda4JacobiTwoH2, toda4JacobiH3]
  refine ⟨by omega, by omega, by grind, by grind,
          by grind, by grind,
          by grind, by grind, by grind, by grind,
          by grind, by grind, by grind, by grind⟩

/-- Symbolic Chebyshev threshold action expressions over ring indeterminates
    `r2` (`sqrt 2`), `r3` (`sqrt 3`), `c8` (`cos(pi/8)`), `s8` (`sin(pi/8)`). -/
def actionN4Bion (r2 : Int) : Int := 16 * (2 - r2)
def actionN4Loop (r2 : Int) : Int := 16 * (r2 - 1)
def actionN6Inst (r3 : Int) : Int := 6 * (2 * r3 - 3)
def actionN6LoopOuter (r3 : Int) : Int := 12 * (2 - r3)
def actionN6LoopCenter (r3 : Int) : Int := 24 * (2 - r3)
def actionN8InstCenter (c8 : Int) : Int := 32 * (1 - c8)
def actionN8InstOuter (r2 c8 s8 : Int) : Int := 16 * (r2 - s8 - c8)
def actionN8LoopInner (r2 c8 : Int) : Int := 16 * (4 * c8 - 2 - r2)
def actionN8LoopOuter (r2 s8 : Int) : Int := 16 * (4 * s8 - r2)

/-- Theorem 20: Universal `4N` Chebyshev collision polynomial factorizations and symbolic
    radical-elimination conservation laws across `N = 4, 6, 8` (`16, 24, 32`), quantified
    universally over arbitrary symbolic ring generators `(x, r2, r3, c8, s8 : Int)`.
    (Evaluation of the elementary trigonometric WKB integrals into these radical forms
    is proved analytically in Proposition 2 and checked numerically to 40 digits.) -/
theorem universal_4n_chebyshev_algebraic_conservation_laws (x r2 r3 c8 s8 : Int) :
    -- Polynomial Chebyshev squares and barrier factorizations:
    (x * x * x * x - 4 * (x * x) + 4 = (x * x - 2) * (x * x - 2)) ∧
    (x * x * x * x * x * x - 6 * (x * x * x * x) + 9 * (x * x) =
      (x * x * x - 3 * x) * (x * x * x - 3 * x)) ∧
    (x * x * x * x * x * x - 6 * (x * x * x * x) + 9 * (x * x) - 4 =
      (x * x - 1) * (x * x - 1) * (x * x - 4)) ∧
    (x * x * x * x * x * x * x * x - 8 * (x * x * x * x * x * x) + 20 * (x * x * x * x) - 16 * (x * x) + 4 =
      (x * x * x * x - 4 * (x * x) + 2) * (x * x * x * x - 4 * (x * x) + 2)) ∧
    (x * x * x * x * x * x * x * x - 8 * (x * x * x * x * x * x) + 20 * (x * x * x * x) - 16 * (x * x) =
      (x * x) * (x * x - 2) * (x * x - 2) * (x * x - 4)) ∧
    -- Universal 4N symbolic radical-elimination laws (N = 4 -> 16, N = 6 -> 24, N = 8 -> 32):
    (actionN4Bion r2 + actionN4Loop r2 = 16) ∧
    (actionN6Inst r3 + actionN6LoopOuter r3 = 6) ∧
    (2 * actionN6Inst r3 + actionN6LoopCenter r3 = 12) ∧
    (4 * actionN6Inst r3 + 2 * actionN6LoopOuter r3 + actionN6LoopCenter r3 = 24) ∧
    (4 * actionN8InstCenter c8 + 4 * actionN8InstOuter r2 c8 s8 +
     3 * actionN8LoopInner r2 c8 + actionN8LoopOuter r2 s8 = 32) ∧
    (2 * actionN8InstCenter c8 + actionN8LoopInner r2 c8 = 32 - 16 * r2) ∧
    (4 * actionN8InstOuter r2 c8 s8 + actionN8LoopInner r2 c8 + actionN8LoopOuter r2 s8 = 32 * r2 - 32) := by
  unfold actionN4Bion actionN4Loop actionN6Inst actionN6LoopOuter actionN6LoopCenter
    actionN8InstCenter actionN8InstOuter actionN8LoopInner actionN8LoopOuter
  refine ⟨by grind, by grind, by grind, by grind, by grind,
          by grind, by grind, by grind, by grind, by grind, by grind, by grind⟩

end MomentumODEWronskian
