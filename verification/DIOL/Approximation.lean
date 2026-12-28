import DIOL.GaussianL2
import Mathlib.Analysis.Calculus.UniformLimitsDeriv

/-!
# Passage to weak derivatives

Correlations of square-integrable maps converge uniformly in the correlation
parameter. Consequently, the identity obtained by rotating smooth maps passes
to the limit when the maps and their derivatives converge in mean square.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology Real Set
open scoped RealInnerProductSpace

namespace DIOL

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)

theorem correlation_one (F G : Lp Y 2 (γ.map (m + ·))) :
    correlation hγ m F G 1 = ⟪F, G⟫ := by
  unfold correlation
  rw [arccos_one]
  exact (Lp.compMeasurePreservingₗᵢ ℝ _ (η_law hγ m 0)).inner_map_map F G

theorem correlation_bound (F G : Lp Y 2 (γ.map (m + ·))) (r : ℝ) :
    |correlation hγ m F G r| ≤ ‖F‖ * ‖G‖ := by
  unfold correlation
  exact (abs_real_inner_le_norm _ _).trans (by rw [output_norm, output_norm])

/-- Mean-square convergence of both arguments gives uniform convergence in the correlation. -/
theorem correlation_uniform {F G : Lp Y 2 (γ.map (m + ·))}
    {Fₙ Gₙ : ℕ → Lp Y 2 (γ.map (m + ·))}
    (hF : Tendsto Fₙ atTop (𝓝 F)) (hG : Tendsto Gₙ atTop (𝓝 G)) :
    TendstoUniformly (fun n => correlation hγ m (Fₙ n) (Gₙ n))
      (correlation hγ m F G) atTop := by
  have hlim : Tendsto (fun n => ‖F - Fₙ n‖ * ‖G‖ + ‖Fₙ n‖ * ‖G - Gₙ n‖)
      atTop (𝓝 0) := by
    simpa using ((((tendsto_const_nhds (x := F)).sub hF).norm.mul
      (tendsto_const_nhds (x := ‖G‖))).add
      (hF.norm.mul ((tendsto_const_nhds (x := G)).sub hG).norm))
  refine Metric.tendstoUniformly_iff.mpr fun ε hε => ?_
  filter_upwards [hlim.eventually (gt_mem_nhds hε)] with n hn
  intro r
  rw [Real.dist_eq, show correlation hγ m F G r - correlation hγ m (Fₙ n) (Gₙ n) r =
    correlation hγ m (F - Fₙ n) G r + correlation hγ m (Fₙ n) (G - Gₙ n) r by
      simp only [correlation, output, map_sub, inner_sub_left, inner_sub_right]
      ring]
  exact (abs_add_le _ _).trans_lt ((add_le_add
    (correlation_bound hγ m (F - Fₙ n) G r)
    (correlation_bound hγ m (Fₙ n) (G - Gₙ n) r)).trans_lt hn)

/-- Uniform approximation of both correlations preserves the derivative
identity on the open interval and continuity at its endpoints. -/
theorem CorrelationStep.of_uniform_limit {B f : ℝ → ℝ} {Bₙ fₙ : ℕ → ℝ → ℝ}
    (hB : TendstoUniformly Bₙ B atTop) (hf : TendstoUniformly fₙ f atTop)
    (hc : ∀ n, CorrelationStep (Bₙ n) (fₙ n)) : CorrelationStep B f where
  continuous := hB.tendstoUniformlyOn.continuousOn
    (Eventually.of_forall fun n => (hc n).continuous)
  continuous_next := hf.tendstoUniformlyOn.continuousOn
    (Eventually.of_forall fun n => (hc n).continuous_next)
  deriv _ hx := hasDerivAt_of_tendstoUniformlyOn isOpen_Ioo hf.tendstoUniformlyOn
    (Eventually.of_forall fun n => (hc n).deriv) (fun r _ => hB.tendsto_at r) hx

end DIOL
