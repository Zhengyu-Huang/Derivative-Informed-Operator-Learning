import DIOL.LinearResponse
import DIOL.OrnsteinUhlenbeck

/-!
# Covariance and the Cameron–Martin embedding

For a centered Gaussian law, the quadratic form of the covariance determines
the scalar identity used in Appendix A.3. We give this implication for any
factorization C = ιι*, then construct one such embedding directly from the law.
-/

noncomputable section

open MeasureTheory ProbabilityTheory ContinuousLinearMap InnerProductSpace
open scoped RealInnerProductSpace

namespace DIOL

variable {X H : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]
  (γ : Measure X) [IsGaussian γ]

/-- The covariance identity in quadratic form, for a centered law. -/
def FactorsCovariance (iota : H →L[ℝ] X) : Prop :=
  ∀ x, (∫ v, ⟪x, v⟫ ^ 2 ∂γ) = ⟪x, iota (adjoint iota x)⟫

omit [BorelSpace X] [SecondCountableTopology X] [IsGaussian γ] in
/-- Parseval gives the variance of each scalar functional in any orthonormal
basis of the space of directions. -/
theorem FactorsCovariance.scalar {iota : H →L[ℝ] X} (hc : FactorsCovariance γ iota)
    {κ : Type*} (e : HilbertBasis κ ℝ H) (L : X →L[ℝ] ℝ) :
    HasSum (fun j => L (iota (e j)) ^ 2) (∫ v, L v ^ 2 ∂γ) := by
  let x := (toDual ℝ X).symm L
  have he (v : X) : L v = ⟪x, v⟫ := toDual_symm_apply.symm
  simp_rw [he]
  rw [hc, ← adjoint_inner_left]
  have h := e.hasSum_inner_mul_inner (adjoint iota x) (adjoint iota x)
  simp_rw [← adjoint_inner_left iota]
  simpa only [sq, real_inner_comm _ (adjoint iota x)] using h

/-- The scalar response of the functional represented by x. -/
def scalarResponse : X →L[ℝ] Lp ℝ 2 γ :=
  (response γ).comp (toDual ℝ X).toContinuousLinearEquiv.toContinuousLinearMap

/-- A realization of the Cameron–Martin space by the closed span of the
scalar responses. Its inclusion into X is the adjoint of the response map. -/
def directionSpace : Submodule ℝ (Lp ℝ 2 γ) :=
  (LinearMap.range (scalarResponse γ)).topologicalClosure

/-- The scalar response space is complete as a closed subspace of L². -/
instance directionSpace_complete : CompleteSpace (directionSpace γ) :=
  (LinearMap.range (scalarResponse γ)).isClosed_topologicalClosure.completeSpace_coe

/-- The scalar response map with codomain restricted to its closed linear span. -/
def scalarField : X →L[ℝ] directionSpace γ :=
  (scalarResponse γ).codRestrict _ fun x =>
    (LinearMap.range (scalarResponse γ)).le_topologicalClosure ⟨x, rfl⟩

/-- The inclusion of the space of directions into the input space. -/
def embedding : directionSpace γ →L[ℝ] X := adjoint (scalarField γ)

theorem embedding_injective : Function.Injective (embedding γ) := by
  have hd : DenseRange (scalarField γ) := by
    refine Metric.denseRange_iff.mpr ?_
    intro y ε hε
    obtain ⟨_, ⟨x, rfl⟩, hx⟩ := Metric.mem_closure_iff.mp
      (show (y : Lp ℝ 2 γ) ∈ closure (Set.range (scalarResponse γ)) from y.property) ε hε
    exact ⟨x, hx⟩
  intro y z hyz
  apply ext_inner_left ℝ
  intro w
  apply hd.induction_on (p := fun u => ⟪u, y⟫ = ⟪u, z⟫) w
    (isClosed_eq (continuous_id.inner continuous_const) (continuous_id.inner continuous_const))
  intro x
  rw [← adjoint_inner_right, ← adjoint_inner_right]
  exact congrArg (fun u => ⟪x, u⟫) hyz

theorem embedding_covariance : FactorsCovariance γ (embedding γ) := by
  intro x
  rw [embedding, adjoint_adjoint, adjoint_inner_right]
  change _ = ⟪scalarResponse γ x, scalarResponse γ x⟫
  rw [L2.inner_def]
  apply integral_congr_ae
  filter_upwards [response_ae γ (toDual ℝ X x)] with v hv
  change _ = ⟪response γ (toDual ℝ X x) v, response γ (toDual ℝ X x) v⟫
  rw [hv, toDual_apply, real_inner_self_eq_norm_sq, Real.norm_eq_abs, sq_abs]

/-- In particular, the inclusion is Hilbert–Schmidt. -/
theorem embedding_hilbertSchmidt {ι κ : Type*} [Countable ι] (b : HilbertBasis ι ℝ X)
    (e : HilbertBasis κ ℝ (directionSpace γ)) :
    HasSum (fun j => ‖embedding γ (e j)‖ ^ 2) (∫ v, ‖v‖ ^ 2 ∂γ) :=
  gaussian_isometry b e (embedding γ) γ ((embedding_covariance γ).scalar γ e)
    (ContinuousLinearMap.id ℝ X)

end DIOL
