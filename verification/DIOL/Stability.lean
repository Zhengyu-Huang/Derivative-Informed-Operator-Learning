import DIOL.Compatibility
import DIOL.Results
import DIOL.Smoothing

/-!
# Gaussian representation and centered finite differences

The input to each result is a pair in the closed cylindrical graph.
Iterating the same condition on the derivative field gives the higher
Sobolev orders of Section 2.2.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology

namespace DIOL.HasGradient

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] [CompleteSpace Y]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)
  {G : Lp Y 2 (γ.map (m + ·))} {U : Lp (Lp Y 2 γ) 2 (γ.map (m + ·))}
  {U₂ : Lp (Lp (Lp Y 2 γ) 2 γ) 2 (γ.map (m + ·))}
  {U₃ : Lp (Lp (Lp (Lp Y 2 γ) 2 γ) 2 γ) 2 (γ.map (m + ·))}

/-- Lemma A.2 for Gaussian inputs in centered coordinates. Convergence of
the derivative fields alone suffices here. For general input laws, see
`DIOL.gaussian_representation`. -/
theorem gaussian_representation (p : HasGradient m G U) {g : ℕ → X → Y}
    (hg : ∀ n, Cylindrical (g n)) {Uₙ : ℕ → Lp (Lp Y 2 γ) 2 (γ.map (m + ·))}
    (hu : ∀ n, Uₙ n =ᵐ[γ.map (m + ·)] response γ ∘ fderiv ℝ (g n))
    (hU : Tendsto Uₙ atTop (𝓝 U)) :
    ‖p.direction hγ m‖ ^ 2 = ‖U‖ ^ 2 ∧
      ∃ Dₙ : ℕ → Lp Y 2 (γ.prod γ),
        (∀ n, Dₙ n =ᵐ[γ.prod γ] fun z => fderiv ℝ (g n) (m + z.1) z.2) ∧
        Tendsto Dₙ atTop (𝓝 (p.direction hγ m)) := by
  have he (n : ℕ) : ∃ d : Lp Y 2 (γ.prod γ),
      d =ᵐ[γ.prod γ] (fun z => fderiv ℝ (g n) (m + z.1) z.2) ∧
      Represents m LinearIsometry.id (Uₙ n) d := by
    obtain ⟨ha, hc, _, hb, hk⟩ := (hg n).regular
    obtain ⟨_, T, d, _, ht, hd, s⟩ := smooth_operator γ m (g n) _ ha hc hb hk
    have h : Uₙ n = T := Lp.ext ((hu n).trans ht.symm)
    exact ⟨d, hd, h.symm ▸ s.represents⟩
  choose Dₙ hd hr using he
  refine ⟨p.norm_sq hγ m, Dₙ, hd, ?_⟩
  rw [tendsto_iff_norm_sub_tendsto_zero] at hU ⊢
  exact hU.congr fun n => ((hr n).distance hγ m (p.spec hγ m).represents).symm

/-- Under Assumption A.1 the joint response equals the classical action. -/
theorem classical [MeasurableSpace Y] [BorelSpace Y] [SecondCountableTopology Y]
    (p : HasGradient m G U) {g : X → Y} (h : Compatible m LinearIsometry.id G U g) :
    ∀ᵐ z ∂(γ.map (m + ·)).prod γ, p.direction hγ m (z.1 - m, z.2) = fderiv ℝ g z.1 z.2 :=
  (p.spec hγ m).classical h

/-- Lemma 3.1. Stability with constant one and strong convergence in L². -/
theorem finite_difference (p : HasGradient m G U) :
    (∀ t > 0, ‖Q (output hγ m G) t‖ ^ 2 ≤ ‖U‖ ^ 2) ∧
    Tendsto (Q (output hγ m G)) (𝓝[>] 0) (𝓝 (p.direction hγ m)) :=
  (p.spec hγ m).finite_difference hγ m

/-- The squared error for two weak derivatives. -/
theorem first_order_rate (p : HasGradient m G U) (p₂ : HasGradient m U U₂) {t : ℝ} (ht : 0 < t) :
    ‖Q (output hγ m G) t - p.direction hγ m‖ ^ 2 ≤ h t ^ 2 / 2 * ‖U₂‖ ^ 2 :=
  (p.spec hγ m).first_order_rate hγ m (p₂.spec hγ m) ht

/-- The squared error for three weak derivatives. -/
theorem second_order_rate (p : HasGradient m G U) (p₂ : HasGradient m U U₂)
    (p₃ : HasGradient m U₂ U₃) {t : ℝ} (ht : 0 < t) :
    ‖Q (output hγ m G) t - p.direction hγ m‖ ^ 2 ≤
      h t ^ 4 * (‖U₂‖ ^ 2 / 16 + ‖U₃‖ ^ 2 / 24) :=
  (p.spec hγ m).second_order_rate hγ m (p₂.spec hγ m) (p₃.spec hγ m) ht

end DIOL.HasGradient
