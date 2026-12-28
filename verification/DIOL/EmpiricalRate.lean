import DIOL.MomentControl

/-!
# A uniform empirical error bound

The constant in Theorem 4.4 is chosen before the time, sample sizes and
sampling law. The only independence assumption concerns whole group losses.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Real
open scoped ENNReal

namespace DIOL

variable {X Y V W : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] [CompleteSpace Y]
  [NormedAddCommGroup V] [InnerProductSpace ℝ V]
  [NormedAddCommGroup W] [InnerProductSpace ℝ W]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)
  {J : V →ₗᵢ[ℝ] Lp Y 2 γ} {J₂ : W →ₗᵢ[ℝ] Lp V 2 γ}
  {F G : Lp Y 2 (γ.map (m + ·))} {T U : Lp V 2 (γ.map (m + ·))}
  {T₂ U₂ : Lp W 2 (γ.map (m + ·))}
  {S D : Lp Y 2 (γ.prod γ)} {S₂ D₂ : Lp V 2 (γ.prod γ)}

include hγ in
/-- Control the fourth moments of both errors, uniformly over all positive times. -/
theorem error_moments (p : WeakDerivative m J G U D) (r : WeakDerivative m J F T S)
    (hG : FourthApproximation m J G U) (hF : FourthApproximation m J F T) :
    ∃ A B : ℝ, FourthBound (fun u => G u - F u) (γ.map (m + ·)) A ∧
      ∀ t > 0, FourthBound (fun z => centeredFD G m t z - S z) (γ.prod γ) B := by
  obtain ⟨c, hc, _, hq⟩ := hG.control hγ m p
  obtain ⟨d, hd, hs, _⟩ := hF.control hγ m r
  refine ⟨_, (π / 2 * c + d) ^ 4, ⟨hG.1.sub hF.1, le_rfl⟩, ?_⟩
  intro t ht
  have hmeas := (Lp.aestronglyMeasurable _).congr (Q_output_ae hγ m G t)
  apply fourthBound_of_radius (hmeas.sub (Lp.aestronglyMeasurable S)) (by positivity)
  rw [ENNReal.ofReal_add (by positivity) hd]
  exact (eLpNorm_sub_le hmeas (Lp.aestronglyMeasurable S) (by norm_num : (1 : ℝ≥0∞) ≤ 4)).trans
    (add_le_add (hq t ht) hs)

include hγ in
/-- Theorem 4.4. Two weak derivatives control the bias. Fourth-moment
approximation controls the variance, uniformly over all finite group sizes. -/
theorem empirical_rate {weight : ℝ} (hw : 0 ≤ weight)
    (p : WeakDerivative m J G U D) (p₂ : WeakDerivative m J₂ U U₂ D₂)
    (r : WeakDerivative m J F T S) (r₂ : WeakDerivative m J₂ T T₂ S₂)
    (hG : FourthApproximation m J G U) (hF : FourthApproximation m J F T) :
    ∃ C : ℝ, 0 ≤ C ∧
    ∀ {I K Ω : Type*} [Fintype I] [Fintype K] [Nonempty I] [Nonempty K]
      [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
      {t : ℝ} {N : ℕ}, 0 < t → 0 < N →
      ∀ {x : ℕ → I → Ω → X} {z : ℕ → K → Ω → X × X},
      (∀ i, MeasurePreserving (x 0 i) μ (γ.map (m + ·))) →
      (∀ k, MeasurePreserving (z 0 k) μ (γ.prod γ)) →
      Groups (fun n => sampledLoss m G F S t weight (x n) (z n)) μ (Set.Iio N) →
      let Xg := fun n => sampledLoss m G F S t weight (x n) (z n)
      √(∫ ω, (empirical Xg N ω - loss (‖G - F‖ ^ 2) weight D S) ^ 2 ∂μ) ≤
        C * (h t ^ 2 + 1 / √(N : ℝ)) := by
  obtain ⟨A, B, hA, hB⟩ := error_moments hγ m p r hG hF
  let b := weight * (‖U₂‖ ^ 2 / 4 + ‖T₂‖ * ‖U₂‖ / 2)
  let v := √(2 * A + 2 * weight ^ 2 * B)
  refine ⟨max b v, le_max_of_le_right (sqrt_nonneg _), ?_⟩
  intro I K Ω _ _ _ _ _ μ _ t N ht hN x z hx hz hg
  apply (empirical_error_bound hγ m p p₂ r r₂ ht hw hN hx hz hg hA (hB t ht)).trans
  rw [mul_add (max b v), ← mul_div_assoc (max b v) 1, mul_one]
  exact add_le_add (mul_le_mul_of_nonneg_right (le_max_left b v) (sq_nonneg _))
    (div_le_div_of_nonneg_right (le_max_right b v) (sqrt_nonneg _))

end DIOL
