import DIOL.Bias
import DIOL.GaussianL2
import DIOL.GroupLoss
import DIOL.Sampling

/-!
# Consistency (Theorem 4.1)

A value observation samples the output error. A pair observation samples the
directional error. Within a group the observations may be dependent. Independence
is used only for averaging across groups at a fixed transition time.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology
open scoped RealInnerProductSpace

namespace DIOL

variable {Ω A Y : Type*} [MeasurableSpace Ω] [MeasurableSpace A]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] {μ : Measure Ω} {ν : Measure A}

/-- Sampling a squared error under its prescribed law recovers the L² norm. -/
theorem sample_sq_error {p : Ω → A} (hp : MeasurePreserving p μ ν)
    (E : Lp Y 2 ν) {e : A → Y} (he : E =ᵐ[ν] e) :
    Integrable (fun ω => ‖e (p ω)‖ ^ 2) μ ∧
      (∫ ω, ‖e (p ω)‖ ^ 2 ∂μ) = ‖E‖ ^ 2 := by
  let R := Lp.compMeasurePreserving p hp E
  have hae : (fun ω => ‖R ω‖ ^ 2) =ᵐ[μ] (fun ω => ‖e (p ω)‖ ^ 2) := by
    filter_upwards [Lp.coeFn_compMeasurePreserving E hp, hp.quasiMeasurePreserving.ae he]
      with ω h₁ h₂
    exact congrArg (fun y => ‖y‖ ^ 2) (h₁.trans h₂)
  constructor
  · exact (integrable_congr hae).mp ((Lp.memLp R).norm.integrable_sq)
  · rw [← integral_congr_ae hae, ← Lp.norm_compMeasurePreserving E hp,
      ← real_inner_self_eq_norm_sq, L2.inner_def]
    simp only [real_inner_self_eq_norm_sq]
    rfl

variable {I J : Type*} [Fintype I] [Fintype J] [Nonempty I] [Nonempty J]
  {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)

/-- One group loss, expressed on the common space of centered coordinates. -/
def sampledLoss (G F : Lp Y 2 (γ.map (m + ·))) (S : Lp Y 2 (γ.prod γ))
    (t weight : ℝ) (x : I → Ω → X) (z : J → Ω → X × X) : Ω → ℝ :=
  Group.loss (fun i w => ‖G (x i w) - F (x i w)‖ ^ 2)
    (fun j w => ‖centeredFD G m t (z j w) - S (z j w)‖ ^ 2) weight

/-- The mean of (3.7) equals the population FD objective. Inputs are indexed
by I and rescaled midpoint–direction pairs by J. The first coordinate of each
pair has been centered by subtracting m. -/
theorem group_expectation (G F : Lp Y 2 (γ.map (m + ·))) (S : Lp Y 2 (γ.prod γ))
    (t weight : ℝ) {x : I → Ω → X} {z : J → Ω → X × X}
    (hx : ∀ i, MeasurePreserving (x i) μ (γ.map (m + ·)))
    (hz : ∀ j, MeasurePreserving (z j) μ (γ.prod γ)) :
    Integrable (sampledLoss m G F S t weight x z) μ ∧
      (∫ ω, sampledLoss m G F S t weight x z ω ∂μ) =
        loss (‖G - F‖ ^ 2) weight (Q (output hγ m G) t) S := by
  have hv (i : I) := sample_sq_error (hx i) (G - F) (Lp.coeFn_sub G F)
  have hdir : (fun u => (Q (output hγ m G) t - S) u) =ᵐ[γ.prod γ]
      (fun u => centeredFD G m t u - S u) := by
    filter_upwards [Lp.coeFn_sub (Q (output hγ m G) t) S, Q_output_ae hγ m G t]
      with u hu he
    exact hu.trans (congrArg (· - S u) he)
  have hd (j : J) := sample_sq_error (hz j) (Q (output hγ m G) t - S) hdir
  refine ⟨(Group.mean_integrable (fun i => (hv i).1)).add
    ((Group.mean_integrable (fun j => (hd j).1)).const_mul weight), ?_⟩
  exact Group.expectation weight (fun i => (hv i).1) (fun j => (hd j).1)
    (fun i => (hv i).2) (fun j => (hd j).2)

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- Theorem 4.1. The first two claims concern N at fixed t. The third
concerns the population objective as t tends to zero. -/
theorem consistency {Z : ℝ → H} {D : H} {B f : ℝ → ℝ} (p : FirstOrder Z D B f)
    (L weight : ℝ) (S : H) {t : ℝ} {Xg : ℕ → Ω → ℝ}
    (g : Groups Xg μ Set.univ) (hi : Integrable (Xg 0) μ)
    (hm : (∫ ω, Xg 0 ω ∂μ) = loss L weight (Q Z t) S) :
    (∀ N : ℕ, 0 < N → (∫ ω, empirical Xg N ω ∂μ) = loss L weight (Q Z t) S) ∧
    (∀ᵐ ω ∂μ, Tendsto (fun N => empirical Xg N ω) atTop (𝓝 (loss L weight (Q Z t) S))) ∧
    Tendsto (fun s => loss L weight (Q Z s) S) (𝓝[>] 0) (𝓝 (loss L weight D S)) := by
  refine ⟨fun n hn => ((g.take n).unbiased hn hi).trans hm, ?_, p.population_consistency L weight S⟩
  simpa only [hm] using g.strong_law hi

end DIOL
