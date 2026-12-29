import Mathlib.Analysis.InnerProductSpace.l2Space
import Mathlib.Probability.Distributions.Gaussian.Fernique

/-!
# Gaussian directional derivatives (Appendix A.3)

The covariance is specified on continuous linear functionals. Parseval's
identity then gives the second moment of a Hilbert-valued linear response.
The last two results give the passage from smooth to weak derivatives.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology
open scoped RealInnerProductSpace

namespace DIOL

variable {X H Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
  [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  {ι κ : Type*} (b : HilbertBasis ι ℝ Y) (e : HilbertBasis κ ℝ H)
  (iota : H →L[ℝ] X) (γ : Measure X) [IsGaussian γ]

private theorem parseval_sq (y : Y) : HasSum (fun i => ⟪b i, y⟫ ^ 2) (‖y‖ ^ 2) := by
  simpa only [real_inner_comm _ y, sq, real_inner_self_eq_norm_sq] using
    b.hasSum_inner_mul_inner y y

include b in
/-- For each continuous functional L, the second moment of L(v) is
‖ι*L‖². The conclusion expresses ‖Aι‖²_HS in the basis e. -/
theorem gaussian_isometry [Countable ι]
    (hcov : ∀ L : X →L[ℝ] ℝ, HasSum (fun j => L (iota (e j)) ^ 2)
      (∫ v, L v ^ 2 ∂γ)) (A : X →L[ℝ] Y) :
    HasSum (fun j => ‖A (iota (e j))‖ ^ 2) (∫ v, ‖A v‖ ^ 2 ∂γ) := by
  let p (i : ι) (v : X) := ⟪b i, A v⟫ ^ 2
  have hp (i : ι) : Integrable (p i) γ :=
    (IsGaussian.memLp_dual γ ((innerSL ℝ (b i)).comp A) 2 (by simp)).integrable_sq
  have hA := (IsGaussian.memLp_id γ 2 (by simp)).continuousLinearMap_comp A
  have hs : HasSum (fun i => ∫ v, p i v ∂γ) (∫ v, ‖A v‖ ^ 2 ∂γ) := by
    have hlim := tendsto_integral_filter_of_dominated_convergence (μ := γ)
      (l := (atTop : Filter (Finset ι))) (F := fun s v => ∑ i ∈ s, p i v)
      (f := fun v => ‖A v‖ ^ 2) (fun v => ‖A v‖ ^ 2)
      (Eventually.of_forall fun s => (integrable_finset_sum s
        (fun i _ => hp i)).aestronglyMeasurable)
      (Eventually.of_forall fun s => ae_of_all _ fun v => by
        rw [Real.norm_of_nonneg (Finset.sum_nonneg (fun _ _ => sq_nonneg _))]
        exact sum_le_hasSum s (fun _ _ => sq_nonneg _) (parseval_sq b (A v)))
      ((memLp_two_iff_integrable_sq_norm hA.aestronglyMeasurable).mp hA)
      (ae_of_all _ fun v => parseval_sq b (A v))
    exact hlim.congr' (Eventually.of_forall fun s =>
      integral_finset_sum s (fun i _ => hp i))
  let c (i : ι) (j : κ) := p i (iota (e j))
  have hr (i : ι) : HasSum (c i) (∫ v, p i v ∂γ) :=
    hcov ((innerSL ℝ (b i)).comp A)
  have hc : Summable (Function.uncurry c) := by
    refine (summable_prod_of_nonneg (f := Function.uncurry c) (fun _ => sq_nonneg _)).mpr
      ⟨fun i => (hr i).summable, ?_⟩
    exact hs.summable.congr (fun i => (hr i).tsum_eq.symm)
  have ht : Summable (fun j => ∑' i, c i j) :=
    ((summable_prod_of_nonneg (f := fun z : κ × ι => c z.2 z.1)
      (fun _ => sq_nonneg _)).mp hc.prod_symm).2
  have cols (j : κ) : ∑' i, c i j = ‖A (iota (e j))‖ ^ 2 :=
    (parseval_sq b _).tsum_eq
  have hsum : ∑' j, ‖A (iota (e j))‖ ^ 2 = ∫ v, ‖A v‖ ^ 2 ∂γ := by
    exact (tsum_congr fun j => (cols j).symm).trans (hc.tsum_comm.trans
      ((tsum_congr fun i => (hr i).tsum_eq).trans hs.tsum_eq))
  rw [← hsum]
  exact (ht.congr cols).hasSum

section Closure

variable {V W : Type*} [NormedAddCommGroup V] [NormedAddCommGroup W]
  {U : V} {Uₙ Uₖ : ℕ → V} {Dₙ Dₖ : ℕ → W}

/-- An isometry on differences makes the responses Cauchy. -/
theorem directional_limit [CompleteSpace W]
    (hU : Tendsto Uₙ atTop (𝓝 U))
    (hiso : ∀ n k, ‖Dₙ n - Dₙ k‖ = ‖Uₙ n - Uₙ k‖) :
    ∃ D, Tendsto Dₙ atTop (𝓝 D) := by
  apply cauchySeq_tendsto_of_complete
  simpa only [Metric.cauchySeq_iff, dist_eq_norm, hiso] using hU.cauchySeq

/-- Two approximations of the same field give the same directional derivative.
A constant second sequence also covers a compatible classical derivative. -/
theorem directional_unique {D E : W}
    (hU : Tendsto Uₙ atTop (𝓝 U)) (hV : Tendsto Uₖ atTop (𝓝 U))
    (hD : Tendsto Dₙ atTop (𝓝 D)) (hE : Tendsto Dₖ atTop (𝓝 E))
    (hiso : ∀ n, ‖Dₙ n - Dₖ n‖ = ‖Uₙ n - Uₖ n‖) : D = E := by
  have h := tendsto_nhds_unique (hD.sub hE).norm
    ((hU.sub hV).norm.congr' (Eventually.of_forall fun n => (hiso n).symm))
  simpa [sub_eq_zero] using h

end Closure

end DIOL
