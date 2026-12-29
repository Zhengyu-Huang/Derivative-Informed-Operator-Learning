import DIOL.Covariance

/-!
# Cameron–Martin directions from a covariance square root

Let S = C^{1/2}. Parameterize the directions by (ker S)ᗮ and embed them
in X by S. This gives the range of S with the inverse-root norm, including
when C has a nontrivial kernel. The inverse is defined only on the range.
-/

noncomputable section

open MeasureTheory ContinuousLinearMap
open scoped RealInnerProductSpace

namespace DIOL

variable {X : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X] (S : X →L[ℝ] X)

/-- The Cameron–Martin inclusion in preimage coordinates. -/
def rootEmbedding : (LinearMap.ker S)ᗮ →L[ℝ] X := S.comp (LinearMap.ker S)ᗮ.subtypeL

theorem rootEmbedding_injective : Function.Injective (rootEmbedding S) := by
  rw [injective_iff_map_eq_zero]
  intro u hu
  exact Subtype.ext (Submodule.disjoint_def.mp (LinearMap.ker S).orthogonal_disjoint
    u (LinearMap.mem_ker.mpr hu) u.property)

variable [CompleteSpace X]

theorem rootEmbedding_range : LinearMap.range (rootEmbedding S) = LinearMap.range S := by
  apply le_antisymm
  · rintro _ ⟨u, rfl⟩
    exact ⟨u, rfl⟩
  · rintro _ ⟨x, rfl⟩
    obtain ⟨y, hy, z, hz, rfl⟩ :=
      Submodule.exists_add_mem_mem_orthogonal (K := LinearMap.ker S) x
    exact ⟨⟨z, hz⟩, by rw [map_add, LinearMap.mem_ker.mp hy, zero_add]; rfl⟩

/-- The linear identification of the space of directions with Ran S. -/
def rootEquiv : (LinearMap.ker S)ᗮ ≃ₗ[ℝ] LinearMap.range S :=
  (LinearEquiv.ofInjective (rootEmbedding S).toLinearMap (rootEmbedding_injective S)).trans
    (LinearEquiv.ofEq _ _ (rootEmbedding_range S))

theorem rootEquiv_apply (u : (LinearMap.ker S)ᗮ) :
    (rootEquiv S u : X) = rootEmbedding S u := rfl

/-- The inverse C^{-1/2} on Ran S takes values orthogonal to ker S. -/
def inverseRoot : LinearMap.range S →ₗ[ℝ] X :=
  (LinearMap.ker S)ᗮ.subtype.comp (rootEquiv S).symm.toLinearMap

theorem apply_inverseRoot (u : LinearMap.range S) : S (inverseRoot S u) = u :=
  congrArg Subtype.val ((rootEquiv S).apply_symm_apply u)

/-- The Cameron–Martin norm of S u is the ambient norm of its inverse image. -/
theorem rootEmbedding_norm (u : (LinearMap.ker S)ᗮ) :
    ‖u‖ = ‖inverseRoot S (rootEquiv S u)‖ := by
  change ‖u‖ = ‖((rootEquiv S).symm (rootEquiv S u) : X)‖
  rw [LinearEquiv.symm_apply_apply, Submodule.norm_coe]

/-- For self-adjoint S the inclusion satisfies ιι* = S². -/
theorem rootEmbedding_comp_adjoint (hS : IsSelfAdjoint S) :
    (rootEmbedding S).comp (adjoint (rootEmbedding S)) = S.comp S := by
  ext x
  have hx : S x ∈ (LinearMap.ker S)ᗮ := by
    rw [orthogonal_ker, hS.adjoint_eq]
    exact (LinearMap.range S).le_topologicalClosure ⟨x, rfl⟩
  rw [rootEmbedding, adjoint_comp, Submodule.adjoint_subtypeL, hS.adjoint_eq]
  change S ((LinearMap.ker S)ᗮ.starProjection (S x)) = S (S x)
  rw [Submodule.starProjection_eq_self_iff.mpr hx]

theorem rootEmbedding_covariance [MeasurableSpace X] (γ : Measure X) (hS : IsSelfAdjoint S)
    (hC : ∀ x, (∫ v, ⟪x, v⟫ ^ 2 ∂γ) = ⟪x, S (S x)⟫) :
    FactorsCovariance γ (rootEmbedding S) := by
  intro x
  change _ = ⟪x, (rootEmbedding S).comp (adjoint (rootEmbedding S)) x⟫
  rw [rootEmbedding_comp_adjoint S hS]
  exact hC x

end DIOL
