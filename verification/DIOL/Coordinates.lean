import DIOL.HilbertSchmidt
import Mathlib.Analysis.InnerProductSpace.Projection.Basic

/-!
# Changing derivative coordinates

The common norm identifies the closures of the Hilbert–Schmidt columns
and Gaussian responses. The coordinate changes below are linear and
continuous on the ambient Hilbert spaces, so they also act on derivative
fields and on smooth approximations of those fields.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

namespace DIOL

/-- Continuous linear maps with equal pointwise norms induce a change of
coordinates between their closed ranges. Extend it by zero on the orthogonal
complement of the first range. -/
private theorem factor_of_equal_norm {E V W : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V] [CompleteSpace V]
    [NormedAddCommGroup W] [NormedSpace ℝ W] [CompleteSpace W]
    (F : E →L[ℝ] V) (G : E →L[ℝ] W) (h : ∀ x, ‖F x‖ = ‖G x‖) :
    ∃ T : V →L[ℝ] W, ‖T‖ ≤ 1 ∧ ∀ x, T (F x) = G x := by
  let S := LinearMap.range F.toLinearMap
  let L := F.toLinearMap.rangeRestrict
  obtain ⟨B, hB⟩ := LinearMap.exists_rightInverse_of_surjective L
    (LinearMap.range_eq_top.mpr F.toLinearMap.surjective_rangeRestrict)
  have hFB (z : S) : F (B z) = z :=
    congrArg (fun u : S => (u : V)) (LinearMap.congr_fun hB z)
  let R : S →ₗᵢ[ℝ] W :=
    { toLinearMap := G.toLinearMap.comp B
      norm_map' := fun z => by
        change ‖G (B z)‖ = ‖z‖
        rw [← h, hFB]
        rfl }
  let j : S →ₗᵢ[ℝ] S.topologicalClosure :=
    { toLinearMap := Submodule.inclusion S.le_topologicalClosure
      norm_map' := fun _ => rfl }
  have hj : DenseRange j := by
    refine Metric.denseRange_iff.mpr ?_
    intro z ε hε
    obtain ⟨x, hx, hdist⟩ := Metric.mem_closure_iff.mp
      (show (z : V) ∈ closure (S : Set V) from z.property) ε hε
    exact ⟨⟨x, hx⟩, hdist⟩
  let U := R.toContinuousLinearMap.extend j.toContinuousLinearMap hj j.isometry.isUniformInducing
  haveI : CompleteSpace S.topologicalClosure :=
    S.isClosed_topologicalClosure.completeSpace_coe
  have he (z : S) : U (j z) = R z := ContinuousLinearMap.extend_eq _ _ _ _ _
  have hiso (z : S.topologicalClosure) : ‖U z‖ = ‖z‖ := by
    apply hj.induction_on (p := fun v => ‖U v‖ = ‖v‖) z
      (isClosed_eq U.continuous.norm continuous_norm)
    intro v
    rw [he, R.norm_map, j.norm_map]
  refine ⟨U.comp S.topologicalClosure.orthogonalProjection, ?_, fun x => ?_⟩
  · apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
    intro v
    rw [ContinuousLinearMap.comp_apply, hiso, one_mul]
    exact S.topologicalClosure.norm_orthogonalProjection_apply_le v
  change U (S.topologicalClosure.orthogonalProjection (j (L x))) = G x
  rw [Submodule.orthogonalProjection_mem_subspace_eq_self]
  rw [he]
  change G (B (L x)) = G x
  apply sub_eq_zero.mp
  rw [← map_sub, ← norm_eq_zero, ← h, map_sub, hFB]
  exact norm_eq_zero.mpr (sub_eq_zero.mpr rfl)

private theorem map_limit {Ω : Type*} [MeasurableSpace Ω] (p : ℝ≥0∞) [Fact (1 ≤ p)] (ρ : Measure Ω)
    {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    {f : ℕ → Ω → E} {g : ℕ → Ω → F} {v : Lp E p ρ} {w : Lp F p ρ}
    (hf : ∀ n, MemLp (f n) p ρ) (hg : ∀ n, MemLp (g n) p ρ)
    (hv : Tendsto (fun n => eLpNorm (f n - ⇑v) p ρ) atTop (𝓝 0))
    (hw : Tendsto (fun n => eLpNorm (g n - ⇑w) p ρ) atTop (𝓝 0))
    (R : E →L[ℝ] F) (he : ∀ n x, R (f n x) = g n x) : R.compLpL p ρ v = w := by
  rw [← Lp.tendsto_Lp_iff_tendsto_eLpNorm'' _ hf _ (Lp.memLp v), Lp.toLp_coeFn] at hv
  rw [← Lp.tendsto_Lp_iff_tendsto_eLpNorm'' _ hg _ (Lp.memLp w), Lp.toLp_coeFn] at hw
  apply tendsto_nhds_unique (((R.compLpL p ρ).continuous.tendsto _).comp hv)
  refine hw.congr fun n => ?_
  apply Lp.ext
  filter_upwards [(hf n).coeFn_toLp, (hg n).coeFn_toLp,
    R.coeFn_compLpL ((hf n).toLp _)] with x hx hy hz
  exact hy.trans (((congrArg R hx).trans (he n x)).symm.trans hz.symm)

variable {X H Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
  [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  {ι κ : Type*} [Countable ι] (b : HilbertBasis ι ℝ Y) (e : HilbertBasis κ ℝ H)
  (iota : H →L[ℝ] X) (γ : Measure X) [IsGaussian γ]
  (hcov : ∀ L : X →L[ℝ] ℝ, HasSum (fun j => L (iota (e j)) ^ 2) (∫ v, L v ^ 2 ∂γ))

/-- The two maps agree with the change of coordinates on every bounded
operator, including every derivative of a smooth cylindrical map. -/
theorem change_coordinates [CompleteSpace Y] :
    ∃ (R : lp (fun _ : κ => Y) 2 →L[ℝ] Lp Y 2 γ)
      (S : Lp Y 2 γ →L[ℝ] lp (fun _ : κ => Y) 2),
      ‖R‖ ≤ 1 ∧ ‖S‖ ≤ 1 ∧
      (∀ A, R (hsColumns b e iota γ hcov A) = response γ A) ∧
      (∀ A, S (response γ A) = hsColumns b e iota γ hcov A) := by
  obtain ⟨R, hr, hR⟩ := factor_of_equal_norm _ _ (hsColumns_norm b e iota γ hcov)
  obtain ⟨S, hs, hS⟩ := factor_of_equal_norm (response γ) (hsColumns b e iota γ hcov)
    (fun A => (hsColumns_norm b e iota γ hcov A).symm)
  exact ⟨R, S, hr, hs, hR, hS⟩

variable (p : ℝ≥0∞) [Fact (1 ≤ p)] (ρ : Measure X) [IsFiniteMeasure ρ]

/-- The same coordinate changes act on the weak limits. Thus the maps on
fields are inverses on the derivative fields obtained by approximation. -/
theorem change_coordinates_limits
    {R : lp (fun _ : κ => Y) 2 →L[ℝ] Lp Y 2 γ}
    {S : Lp Y 2 γ →L[ℝ] lp (fun _ : κ => Y) 2}
    (hR : ∀ A, R (hsColumns b e iota γ hcov A) = response γ A)
    (hS : ∀ A, S (response γ A) = hsColumns b e iota γ hcov A)
    {g : ℕ → X → Y} (hg : ∀ n, Cylindrical (g n))
    {B : Lp (lp (fun _ : κ => Y) 2) p ρ} {U : Lp (Lp Y 2 γ) p ρ}
    (hB : Tendsto (fun n => eLpNorm (hsColumns b e iota γ hcov ∘ fderiv ℝ (g n) - ⇑B) p ρ)
      atTop (𝓝 0))
    (hU : Tendsto (fun n => eLpNorm (response γ ∘ fderiv ℝ (g n) - ⇑U) p ρ) atTop (𝓝 0)) :
    R.compLpL p ρ B = U ∧ S.compLpL p ρ U = B := by
  have h₁ := fun n => (hg n).memLp_derivative p ρ (hsColumns b e iota γ hcov)
  have h₂ := fun n => (hg n).memLp_derivative p ρ (response γ)
  exact ⟨map_limit p ρ h₁ h₂ hB hU R (fun _ _ => hR _),
    map_limit p ρ h₂ h₁ hU hB S (fun _ _ => hS _)⟩

end DIOL
