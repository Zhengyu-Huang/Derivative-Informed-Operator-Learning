import DIOL.CylindricalFourth
import DIOL.EmpiricalRate
import DIOL.GroupSample
import DIOL.Smoothing

/-!
# Consistency and error of the grouped training loss

The target G and surrogate F have weak derivatives U and T. Each group
uses one Gaussian base and M independent noises. All unordered pairs enter
the empirical loss, which uses only the outputs of G and the directional
response of F. The limiting objective measures the error of the fields.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Real Filter Topology

namespace DIOL.HasGradient

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] [CompleteSpace Y]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)
  {G F : Lp Y 2 (γ.map (m + ·))} {U T : Lp (Lp Y 2 γ) 2 (γ.map (m + ·))}

/-- The loss of the two directional responses is exactly the Sobolev loss. -/
theorem sobolev_loss (p : HasGradient m G U) (r : HasGradient m F T) (weight : ℝ) :
    loss (‖G - F‖ ^ 2) weight (p.direction hγ m) (r.direction hγ m) =
      ‖G - F‖ ^ 2 + weight * ‖U - T‖ ^ 2 := by
  rw [loss, norm_sub_sq_real (p.direction hγ m) (r.direction hγ m),
    p.norm_sq, r.norm_sq, (p.spec hγ m).pairing hγ m (r.spec hγ m), norm_sub_sq_real U T]

/-- Unbiasedness for a finite sample uses only the law of each group.
The finite difference requires only square integrability of the target. -/
theorem unbiased (G : Lp Y 2 (γ.map (m + ·))) (r : HasGradient m F T)
    {t : ℝ} (ht : 0 < t) (weight : ℝ) {N M : ℕ} (hN : 0 < N) (hM : 2 ≤ M)
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    (R : ℕ → Ω → GroupSample.Draw X M)
    (hlaw : ∀ n < N, MeasurePreserving (R n) μ (GroupSample.law γ M)) :
    let Xg := fun n => sampledLoss m G F (r.direction hγ m) t weight
      (GroupSample.inputs m t R n) (GroupSample.pairs m t R n)
    (∫ ω, empirical Xg N ω ∂μ) =
      loss (‖G - F‖ ^ 2) weight (Q (output hγ m G) t) (r.direction hγ m) := by
  haveI : NeZero M := ⟨by omega⟩
  haveI : Nonempty (Pairs M) := pairs_nonempty hM
  have h (n : ℕ) (hn : n ∈ Finset.range N) :=
    group_expectation hγ m G F (r.direction hγ m) t weight
      (x := GroupSample.inputs m t R n) (z := GroupSample.pairs m t R n)
      (fun j : Fin M => (GroupSample.input_law hγ m ht j).comp (hlaw n (Finset.mem_range.mp hn)))
      (fun k : Pairs M => (GroupSample.pair_law hγ m ht k).comp (hlaw n (Finset.mem_range.mp hn)))
  have hn : (N : ℝ) ≠ 0 := by positivity
  dsimp only [empirical]
  rw [integral_div, integral_finset_sum _ (fun i hi => (h i hi).1),
    Finset.sum_congr rfl (fun i hi => (h i hi).2)]
  simp [hn]

/-- Theorem 4.1. At fixed t the empirical loss is unbiased and converges
almost surely to the population FD loss L t. The latter converges to the
Sobolev loss as the time decreases to zero. -/
theorem consistency (p : HasGradient m G U) (r : HasGradient m F T)
    {t : ℝ} (ht : 0 < t) (weight : ℝ) {M : ℕ} (hM : 2 ≤ M)
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    (R : ℕ → Ω → GroupSample.Draw X M)
    (hlaw : ∀ n, MeasurePreserving (R n) μ (GroupSample.law γ M))
    (hind : Pairwise fun i j => IndepFun (R i) (R j) μ) :
    let L := fun s => loss (‖G - F‖ ^ 2) weight (Q (output hγ m G) s) (r.direction hγ m)
    let Xg := fun n => sampledLoss m G F (r.direction hγ m) t weight
      (GroupSample.inputs m t R n) (GroupSample.pairs m t R n)
    (∀ N : ℕ, 0 < N → (∫ ω, empirical Xg N ω ∂μ) = L t) ∧
    (∀ᵐ ω ∂μ, Tendsto (fun N => empirical Xg N ω) atTop (𝓝 (L t))) ∧
    Tendsto L (𝓝[>] 0) (𝓝 (‖G - F‖ ^ 2 + weight * ‖U - T‖ ^ 2)) := by
  haveI : NeZero M := ⟨by omega⟩
  haveI : Nonempty (Pairs M) := pairs_nonempty hM
  obtain ⟨hx, hz, hg⟩ := GroupSample.sampling hγ m ht hM R (s := Set.univ)
    trivial (fun n _ => hlaw n) (fun _ _ _ _ h => hind h) G F (r.direction hγ m) weight
  rw [← p.sobolev_loss hγ m r weight]
  exact (p.spec hγ m).consistency hγ m F (r.direction hγ m) hx hz hg

/-- Theorem 4.4. Two weak derivatives and cylindrical approximation in
W^{1,4} give a common constant for all t > 0, N ≥ 1 and M ≥ 2. -/
theorem empirical_rate {weight : ℝ} (hw : 0 ≤ weight)
    {U₂ T₂ : Lp (Lp (Lp Y 2 γ) 2 γ) 2 (γ.map (m + ·))}
    (hG : HasGradient4 m G U) (p₂ : HasGradient m U U₂)
    (hF : HasGradient4 m F T) (r₂ : HasGradient m T T₂) :
    ∃ C : ℝ, 0 ≤ C ∧
    ∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
      {t : ℝ} {N M : ℕ}, 0 < t → 0 < N → 2 ≤ M →
      ∀ R : ℕ → Ω → GroupSample.Draw X M,
      (∀ n < N, MeasurePreserving (R n) μ (GroupSample.law γ M)) →
      ((Set.Iio N).Pairwise fun i j => IndepFun (R i) (R j) μ) →
      let Xg := fun n => sampledLoss m G F ((hF.toHasGradient m).direction hγ m) t weight
        (GroupSample.inputs m t R n) (GroupSample.pairs m t R n)
      √(∫ ω, (empirical Xg N ω - (‖G - F‖ ^ 2 + weight * ‖U - T‖ ^ 2)) ^ 2 ∂μ) ≤
        C * (h t ^ 2 + 1 / √(N : ℝ)) := by
  have p := hG.toHasGradient m
  have r := hF.toHasGradient m
  obtain ⟨C, hc, h⟩ := DIOL.empirical_rate hγ m hw (p.spec hγ m) (p₂.spec hγ m)
    (r.spec hγ m) (r₂.spec hγ m) ((hG.toW14 m).fourthApproximation m)
      ((hF.toW14 m).fourthApproximation m)
  refine ⟨C, hc, ?_⟩
  intro Ω _ μ _ t N M ht hN hM R hlaw hind
  haveI : NeZero M := ⟨by omega⟩
  haveI : Nonempty (Pairs M) := pairs_nonempty hM
  obtain ⟨hx, hz, hg⟩ := GroupSample.sampling hγ m ht hM R (s := Set.Iio N)
    hN hlaw hind G F (r.direction hγ m) weight
  rw [← p.sobolev_loss hγ m r weight]
  exact h ht hN hx hz hg

end DIOL.HasGradient
