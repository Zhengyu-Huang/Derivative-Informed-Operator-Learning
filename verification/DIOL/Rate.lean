import DIOL.FourthMoment
import DIOL.Results

/-!
# Error bound for the empirical finite-difference loss (Theorem 4.4)

The hypotheses on fourth moments concern a single input and a single pair.
The constants are independent of the number of labels, pairs and groups.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Real

namespace DIOL

variable {Ω E Y : Type*} [MeasurableSpace Ω] [MeasurableSpace E]
  {μ : Measure Ω} {ν : Measure E} [NormedAddCommGroup Y]

/-- An integrable fourth power with a specified upper bound on its mean. -/
structure FourthBound (e : E → Y) (ν : Measure E) (A : ℝ) : Prop where
  memLp : MemLp e 4 ν
  bound : (∫ u, ‖e u‖ ^ 4 ∂ν) ≤ A

/-- Sampling transfers the fourth-moment estimate to a squared error. -/
theorem FourthBound.sample {e : E → Y} {A : ℝ} (h : FourthBound e ν A)
    {p : Ω → E} (hp : MeasurePreserving p μ ν) :
    MemLp (fun ω => ‖e (p ω)‖ ^ 2) 2 μ ∧ (∫ ω, (‖e (p ω)‖ ^ 2) ^ 2 ∂μ) ≤ A := by
  have he : MemLp e (↑(4 : ℕ)) ν := by simpa using h.memLp
  have hi := he.integrable_norm_pow (by decide)
  have hs : AEStronglyMeasurable (fun ω => ‖e (p ω)‖ ^ 2) μ :=
    (he.comp_measurePreserving hp).aestronglyMeasurable.norm.pow 2
  rw [memLp_two_iff_integrable_sq hs]
  simp only [← pow_mul, show (2 : ℕ) * 2 = 4 from rfl]
  refine ⟨hp.integrable_comp_of_integrable hi, ?_⟩
  have hmeas : AEStronglyMeasurable (fun u => ‖e u‖ ^ 4) (μ.map p) := by
    rw [hp.map_eq]
    exact hi.aestronglyMeasurable
  rw [← integral_map hp.measurable.aemeasurable hmeas, hp.map_eq]
  exact h.bound

variable {I K X V W : Type*} [Fintype I] [Fintype K] [Nonempty I] [Nonempty K]
  [IsProbabilityMeasure μ] [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [InnerProductSpace ℝ Y] [NormedAddCommGroup V] [InnerProductSpace ℝ V]
  [NormedAddCommGroup W] [InnerProductSpace ℝ W]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)
  {J : V →ₗᵢ[ℝ] Lp Y 2 γ} {J₂ : W →ₗᵢ[ℝ] Lp V 2 γ}
  {F G : Lp Y 2 (γ.map (m + ·))} {T U : Lp V 2 (γ.map (m + ·))}
  {T₂ U₂ : Lp W 2 (γ.map (m + ·))}
  {S D : Lp Y 2 (γ.prod γ)} {S₂ D₂ : Lp V 2 (γ.prod γ)}

include hγ in
/-- Bound (4.5) with separate bias and sampling constants. A uniform choice
of B₄ yields a bound uniform in the step size. -/
theorem empirical_error_bound {t weight A B₄ : ℝ} {N : ℕ}
    (p : WeakDerivative m J G U D) (p₂ : WeakDerivative m J₂ U U₂ D₂)
    (r : WeakDerivative m J F T S) (r₂ : WeakDerivative m J₂ T T₂ S₂)
    (ht : 0 < t) (hw : 0 ≤ weight) (hN : 0 < N)
    {x : ℕ → I → Ω → X} {z : ℕ → K → Ω → X × X}
    (hx : ∀ i, MeasurePreserving (x 0 i) μ (γ.map (m + ·)))
    (hz : ∀ k, MeasurePreserving (z 0 k) μ (γ.prod γ))
    (hg : Groups (fun n => sampledLoss m G F S t weight (x n) (z n)) μ (Set.Iio N))
    (hA : FourthBound (fun u => G u - F u) (γ.map (m + ·)) A)
    (hB : FourthBound (fun u => centeredFD G m t u - S u) (γ.prod γ) B₄) :
    let Xg := fun n => sampledLoss m G F S t weight (x n) (z n)
    √(∫ ω, (empirical Xg N ω - loss (‖G - F‖ ^ 2) weight D S) ^ 2 ∂μ) ≤
      weight * (‖U₂‖ ^ 2 / 4 + ‖T₂‖ * ‖U₂‖ / 2) * h t ^ 2 +
        √(2 * A + 2 * weight ^ 2 * B₄) / √(N : ℝ) := by
  have hv := fun i => hA.sample (hx i)
  have hd := fun k => hB.sample (hz k)
  have hsq := Group.loss_memLp (fun i => (hv i).1) (fun k => (hd k).1) weight
  apply hg.rms_le hN hsq
  · rw [(group_expectation hγ m G F S t weight hx hz).2]
    exact p.bias_bound hγ m p₂ r r₂ ht hw _
  · exact (variance_le_expectation_sq hsq.aestronglyMeasurable).trans
      (Group.second_moment weight (fun i => (hv i).1) (fun k => (hd k).1)
        (fun i => (hv i).2) (fun k => (hd k).2))

end DIOL
