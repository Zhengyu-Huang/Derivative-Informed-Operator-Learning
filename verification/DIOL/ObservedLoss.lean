import DIOL.Stability
import DIOL.Training

/-!
# Observed squared loss (Section 3.2)

Equations (3.7) and (3.8) use squared errors without relative normalization.
The relative losses in Remark 3.3 are outside the scope of these estimates.

The target labels come from a chosen representative g. The surrogate f is
evaluated at each input and differentiated at each rescaled midpoint. For
fixed t, Assumption A.1 and the group laws identify this loss almost surely
with the one in response coordinates, simultaneously for all sample sizes.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Real Filter Topology

namespace DIOL

variable {X Y Ω : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] {M : ℕ}

namespace GroupSample

/-- Formula (3.7). Each pair j < k uses the two stored labels in increasing
index order. The classical derivative acts on the normalized input increment. -/
def observedLoss (m : X) (g f : X → Y) (t weight : ℝ) : Draw X M → ℝ :=
  Group.loss (fun j z => ‖g (input m t j z) - f (input m t j z)‖ ^ 2)
    (fun k : Pairs M => fun z =>
      let xj := input m t k.1.1 z
      let xk := input m t k.1.2 z
      let p := recover m t (xj, xk)
      ‖(h t)⁻¹ • (g xk - g xj) - fderiv ℝ f p.1 p.2‖ ^ 2) weight

end GroupSample

variable [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [MeasurableSpace Y] [BorelSpace Y] [SecondCountableTopology Y] [CompleteSpace Y]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ u, id u ∂γ = 0) (m : X)
  {G F : Lp Y 2 (γ.map (m + ·))} {U T : Lp (Lp Y 2 γ) 2 (γ.map (m + ·))}
  {g f : X → Y} {t : ℝ}

namespace GroupSample

/-- The chosen representatives and the classical action agree with the
weak formulation on one full-measure set for all labels and pairs. -/
theorem observedLoss_ae (r : HasGradient m F T)
    (hg : G =ᵐ[γ.map (m + ·)] g) (hf : Compatible m LinearIsometry.id F T f)
    (ht : 0 < t) (weight : ℝ) :
    observedLoss m g f t weight =ᵐ[law γ M]
      sampledLoss m G F (r.direction hγ m) t weight (input m t) (pair m t) := by
  have hv : ∀ᵐ z ∂law γ M, ∀ j, G (input m t j z) = g (input m t j z) ∧
      F (input m t j z) = f (input m t j z) :=
    ae_all_iff.mpr fun j => (input_law hγ m ht j).quasiMeasurePreserving.ae
      (hg.and hf.representative)
  have hs : MeasurePreserving (m + ·) γ (γ.map (m + ·)) := ⟨by fun_prop, rfl⟩
  have hd : ∀ᵐ z ∂law γ M, ∀ k : Pairs M,
      let p := recover m t (input m t k.1.1 z, input m t k.1.2 z)
      r.direction hγ m (pair m t k z) = fderiv ℝ f p.1 p.2 := by
    refine ae_all_iff.mpr fun k => ?_
    have hp := (hs.prod (MeasurePreserving.id γ)).comp (pair_law hγ m ht k)
    simpa only [Function.comp_apply, Prod.map, id, pair, add_sub_cancel] using
      hp.quasiMeasurePreserving.ae (r.classical hγ m hf)
  filter_upwards [hv, hd] with z hz he
  simp only [observedLoss, sampledLoss, Group.loss, Group.mean, pair_fd G m ht, hz, he]

variable [MeasurableSpace Ω] {μ : Measure Ω}

/-- Formula (3.8) agrees almost surely with the empirical loss in Theorems
4.1 and 4.4. Only the first N draws need to have the group law. -/
theorem observedEmpirical_ae (r : HasGradient m F T)
    (hg : G =ᵐ[γ.map (m + ·)] g) (hf : Compatible m LinearIsometry.id F T f)
    (ht : 0 < t) (weight : ℝ) {N : ℕ} (R : ℕ → Ω → Draw X M)
    (hlaw : ∀ n < N, MeasurePreserving (R n) μ (law γ M)) :
    empirical (fun n => observedLoss m g f t weight ∘ R n) N =ᵐ[μ]
      empirical (fun n => sampledLoss m G F (r.direction hγ m) t weight
        (inputs m t R n) (pairs m t R n)) N := by
  have he : ∀ᵐ ω ∂μ, ∀ n < N, observedLoss m g f t weight (R n ω) =
      sampledLoss m G F (r.direction hγ m) t weight (inputs m t R n) (pairs m t R n) ω :=
    ae_all_iff.mpr fun n => ae_all_iff.mpr fun hn =>
      (hlaw n hn).quasiMeasurePreserving.ae (observedLoss_ae hγ m r hg hf ht weight)
  filter_upwards [he] with ω hω
  exact congrArg (· / (N : ℝ)) (Finset.sum_congr rfl fun n hn => hω n (Finset.mem_range.mp hn))

/-- For an infinite sequence of draws, the same event works for every N. -/
theorem observedEmpirical_ae_all (r : HasGradient m F T)
    (hg : G =ᵐ[γ.map (m + ·)] g) (hf : Compatible m LinearIsometry.id F T f)
    (ht : 0 < t) (weight : ℝ) (R : ℕ → Ω → Draw X M)
    (hlaw : ∀ n, MeasurePreserving (R n) μ (law γ M)) :
    ∀ᵐ ω ∂μ, ∀ N, empirical (fun n => observedLoss m g f t weight ∘ R n) N ω =
      empirical (fun n => sampledLoss m G F (r.direction hγ m) t weight
        (inputs m t R n) (pairs m t R n)) N ω :=
  ae_all_iff.mpr fun _ => observedEmpirical_ae hγ m r hg hf ht weight R (fun n _ => hlaw n)

end GroupSample

namespace HasGradient

open GroupSample

/-- Finite-sample unbiasedness for the observed loss (3.8). Each group has
the prescribed law. Dependence across groups is allowed. -/
theorem observed_unbiased (r : HasGradient m F T)
    (hg : G =ᵐ[γ.map (m + ·)] g) (hf : Compatible m LinearIsometry.id F T f)
    (ht : 0 < t) (weight : ℝ) {N : ℕ} (hN : 0 < N) (hM : 2 ≤ M)
    [MeasurableSpace Ω] {μ : Measure Ω} (R : ℕ → Ω → Draw X M)
    (hlaw : ∀ n < N, MeasurePreserving (R n) μ (law γ M)) :
    (∫ ω, empirical (fun n => observedLoss m g f t weight ∘ R n) N ω ∂μ) =
      loss (‖G - F‖ ^ 2) weight (Q (output hγ m G) t) (r.direction hγ m) :=
  (integral_congr_ae (observedEmpirical_ae hγ m r hg hf ht weight R hlaw)).trans
    (unbiased hγ m G r ht weight hN hM R hlaw)

/-- Theorem 4.1 for the stored labels and the classical surrogate derivative.
At fixed t, the empirical loss is unbiased and converges almost surely to
the population FD objective. This objective tends to the Sobolev loss. -/
theorem observed_consistency (p : HasGradient m G U) (r : HasGradient m F T)
    (hg : G =ᵐ[γ.map (m + ·)] g) (hf : Compatible m LinearIsometry.id F T f)
    (ht : 0 < t) (weight : ℝ) (hM : 2 ≤ M)
    [MeasurableSpace Ω] {μ : Measure Ω} (R : ℕ → Ω → Draw X M)
    (hlaw : ∀ n, MeasurePreserving (R n) μ (law γ M))
    (hind : Pairwise fun i j => IndepFun (R i) (R j) μ) :
    let L := fun s => loss (‖G - F‖ ^ 2) weight (Q (output hγ m G) s) (r.direction hγ m)
    let Xg := fun n => observedLoss m g f t weight ∘ R n
    (∀ N : ℕ, 0 < N → (∫ ω, empirical Xg N ω ∂μ) = L t) ∧
    (∀ᵐ ω ∂μ, Tendsto (fun N => empirical Xg N ω) atTop (𝓝 (L t))) ∧
    Tendsto L (𝓝[>] 0) (𝓝 (‖G - F‖ ^ 2 + weight * ‖U - T‖ ^ 2)) := by
  obtain ⟨_, hs, htend⟩ := p.consistency hγ m r ht weight hM R hlaw hind
  refine ⟨fun N hN => r.observed_unbiased hγ m hg hf ht weight hN hM R (fun n _ => hlaw n),
    ?_, htend⟩
  filter_upwards [hs, observedEmpirical_ae_all hγ m r hg hf ht weight R hlaw] with ω hω he
  exact hω.congr fun N => (he N).symm

include hγ in
/-- Theorem 4.4 for the observed loss (3.8) under Assumption A.1. One constant
works for every t > 0, N ≥ 1 and M ≥ 2 and every choice of representatives. -/
theorem observed_empirical_rate {weight : ℝ} (hw : 0 ≤ weight)
    {U₂ T₂ : Lp (Lp (Lp Y 2 γ) 2 γ) 2 (γ.map (m + ·))}
    (hG : HasGradient4 m G U) (p₂ : HasGradient m U U₂)
    (hF : HasGradient4 m F T) (r₂ : HasGradient m T T₂) :
    ∃ C : ℝ, 0 ≤ C ∧
    ∀ {g f : X → Y}, (G =ᵐ[γ.map (m + ·)] g) → Compatible m LinearIsometry.id F T f →
    ∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
      {t : ℝ} {N M : ℕ}, 0 < t → 0 < N → 2 ≤ M →
      ∀ R : ℕ → Ω → Draw X M,
      (∀ n < N, MeasurePreserving (R n) μ (law γ M)) →
      ((Set.Iio N).Pairwise fun i j => IndepFun (R i) (R j) μ) →
      let Xg := fun n => observedLoss m g f t weight ∘ R n
      √(∫ ω, (empirical Xg N ω - (‖G - F‖ ^ 2 + weight * ‖U - T‖ ^ 2)) ^ 2 ∂μ) ≤
        C * (h t ^ 2 + 1 / √(N : ℝ)) := by
  obtain ⟨C, hc, hbound⟩ := empirical_rate hγ m hw hG p₂ hF r₂
  refine ⟨C, hc, ?_⟩
  intro g f hg hf Ω _ μ _ t N M ht hN hM R hlaw hind
  have he := observedEmpirical_ae hγ m (hF.toHasGradient m) hg hf ht weight R hlaw
  refine le_of_eq_of_le (congrArg Real.sqrt (integral_congr_ae ?_))
    (hbound ht hN hM R hlaw hind)
  filter_upwards [he] with ω hω
  rw [hω]

end HasGradient

end DIOL
