import DIOL.Sobolev
import Mathlib.Analysis.InnerProductSpace.Adjoint

/-!
# Ornstein–Uhlenbeck averaging and derivative smoothing

Parameterize the transition by its correlation r. Its L² operator is defined
by duality against functions of the initial input. In the notation of the
paper, the operator at r = q t is the OU average at time −log(q t).
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology Real ContinuousLinearMap
open scoped RealInnerProductSpace

namespace DIOL

variable {X Y V : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] [CompleteSpace Y]
  [NormedAddCommGroup V] [InnerProductSpace ℝ V] [CompleteSpace V]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)

/-- Pull back along the transition and average out the independent noise. -/
def ou (r : ℝ) : Lp Y 2 (γ.map (m + ·)) →L[ℝ] Lp Y 2 (γ.map (m + ·)) :=
  (adjoint (Lp.compMeasurePreservingₗᵢ (E := Y) (p := 2) ℝ _
    (η_law hγ m 0)).toContinuousLinearMap).comp
    (Lp.compMeasurePreservingₗᵢ ℝ _ (η_law hγ m (arccos r))).toContinuousLinearMap

/-- Pairing against the OU average gives the two-input correlation. -/
theorem ou_pairing (r : ℝ) (F G : Lp Y 2 (γ.map (m + ·))) :
    ⟪F, ou hγ m r G⟫ = correlation hγ m F G r := by
  rw [ou, comp_apply, adjoint_inner_right]
  rfl

theorem ou_contraction (r : ℝ) (G : Lp Y 2 (γ.map (m + ·))) :
    ‖ou hγ m r G‖ ≤ ‖G‖ := by
  have h := (le_abs_self _).trans (correlation_bound hγ m (ou hγ m r G) G r)
  rw [← ou_pairing, real_inner_self_eq_norm_sq] at h
  nlinarith [norm_nonneg G]

/-- The strong convergence estimate in Appendix C.4. -/
theorem ou_error_sq (r : ℝ) (U : Lp Y 2 (γ.map (m + ·))) :
    ‖ou hγ m r U - U‖ ^ 2 ≤ 2 * (correlation hγ m U U 1 - correlation hγ m U U r) := by
  rw [norm_sub_sq_real, real_inner_comm, ou_pairing, correlation_one, real_inner_self_eq_norm_sq]
  nlinarith [ou_contraction hγ m r U, norm_nonneg (ou hγ m r U)]

variable {J : V →ₗᵢ[ℝ] Lp Y 2 γ} {F G : Lp Y 2 (γ.map (m + ·))}
  {T U : Lp V 2 (γ.map (m + ·))} {S D : Lp Y 2 (γ.prod γ)}

omit [CompleteSpace Y] in
/-- Equation (B.6) as a pairing with the OU average. -/
theorem WeakDerivative.mixed (p : WeakDerivative m J F T S) (r : WeakDerivative m J G U D)
    {t : ℝ} (ht : 0 < t) :
    ⟪S, Q (output hγ m G) t⟫ = ⟪T, ou hγ m (q t) U⟫ := by
  rw [ou_pairing, mixed_of_test ht (p.test hγ m r)]

end DIOL
