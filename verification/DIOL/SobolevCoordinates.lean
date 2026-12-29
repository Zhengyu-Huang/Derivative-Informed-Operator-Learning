import DIOL.Coordinates
import DIOL.CylindricalFourth
import DIOL.Postcomposition

/-!
# The Sobolev domains in column and response coordinates

The approximating functions and the norm on their values are the same in
both descriptions. Only the representation of the derivative field changes.
We first remove the choice of representatives in the graph, then use the
equal distances between the two sets of derivative coordinates.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

namespace DIOL

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  {γ : Measure X} [IsGaussian γ] (m : X)
  {G : Lp Y 2 (γ.map (m + ·))} {U : Lp (Lp Y 2 γ) 2 (γ.map (m + ·))}

private theorem response_limits_iff (p : ℝ≥0∞) :
    (∃ (Gₙ : ℕ → Lp Y 2 (γ.map (m + ·))) (Uₙ : ℕ → Lp (Lp Y 2 γ) 2 (γ.map (m + ·))),
      Tendsto (fun n => eLpNorm (⇑(Gₙ n) - ⇑G) p (γ.map (m + ·))) atTop (𝓝 0) ∧
      Tendsto (fun n => eLpNorm (⇑(Uₙ n) - ⇑U) p (γ.map (m + ·))) atTop (𝓝 0) ∧
      ∀ n, (Gₙ n, Uₙ n) ∈ cylindricalGraph m γ Y) ↔
    ∃ g : ℕ → X → Y, (∀ n, Cylindrical (g n)) ∧
      Tendsto (fun n => eLpNorm (g n - ⇑G) p (γ.map (m + ·))) atTop (𝓝 0) ∧
      Tendsto (fun n => eLpNorm (response γ ∘ fderiv ℝ (g n) - ⇑U) p (γ.map (m + ·)))
        atTop (𝓝 0) := by
  constructor
  · rintro ⟨Gₙ, Uₙ, hG, hU, h⟩
    have hd (n : ℕ) : ∃ g : X → Y, Cylindrical g ∧ Gₙ n =ᵐ[γ.map (m + ·)] g ∧
        Uₙ n =ᵐ[γ.map (m + ·)] response γ ∘ fderiv ℝ g := h n
    choose g hg hv hu using hd
    exact ⟨g, hg, hG.congr (fun n => eLpNorm_congr_ae ((hv n).sub EventuallyEq.rfl)),
      hU.congr (fun n => eLpNorm_congr_ae ((hu n).sub EventuallyEq.rfl))⟩
  · rintro ⟨g, hg, hG, hU⟩
    have hv (n : ℕ) : MemLp (g n) 2 (γ.map (m + ·)) := by
      obtain ⟨_, _, C, hb, _⟩ := (hg n).regular
      exact MemLp.of_bound (hg n).smooth.continuous.aestronglyMeasurable C (ae_of_all _ hb)
    have hu (n : ℕ) := (hg n).memLp_derivative 2 (γ.map (m + ·)) (response γ)
    refine ⟨fun n => (hv n).toLp _, fun n => (hu n).toLp _, ?_, ?_, fun n =>
      ⟨g n, hg n, (hv n).coeFn_toLp, (hu n).coeFn_toLp⟩⟩
    · exact hG.congr fun n => eLpNorm_congr_ae ((hv n).coeFn_toLp.symm.sub EventuallyEq.rfl)
    · exact hU.congr fun n => eLpNorm_congr_ae ((hu n).coeFn_toLp.symm.sub EventuallyEq.rfl)

/-- The closed graph is exactly simultaneous approximation of values
and Gaussian derivative fields by the same cylindrical sequence. -/
theorem hasGradient_iff_response_limit :
    HasGradient m G U ↔
    ∃ g : ℕ → X → Y, (∀ n, Cylindrical (g n)) ∧
      Tendsto (fun n => eLpNorm (g n - ⇑G) 2 (γ.map (m + ·))) atTop (𝓝 0) ∧
      Tendsto (fun n => eLpNorm (response γ ∘ fderiv ℝ (g n) - ⇑U) 2 (γ.map (m + ·)))
        atTop (𝓝 0) := by
  rw [hasGradient_iff, ← response_limits_iff]
  simp only [Lp.tendsto_Lp_iff_tendsto_eLpNorm']

/-- The two limits defining the fourth-moment condition
are taken in L⁴ even though the graph uses L² classes. -/
theorem hasGradient4_iff_response_limit :
    HasGradient4 m G U ↔ MemLp G 4 (γ.map (m + ·)) ∧ MemLp U 4 (γ.map (m + ·)) ∧
    ∃ g : ℕ → X → Y, (∀ n, Cylindrical (g n)) ∧
      Tendsto (fun n => eLpNorm (g n - ⇑G) 4 (γ.map (m + ·))) atTop (𝓝 0) ∧
      Tendsto (fun n => eLpNorm (response γ ∘ fderiv ℝ (g n) - ⇑U) 4 (γ.map (m + ·)))
        atTop (𝓝 0) := by
  rw [HasGradient4, response_limits_iff]

variable [CompleteSpace Y] {H ι κ : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [Countable ι] (b : HilbertBasis ι ℝ Y) (e : HilbertBasis κ ℝ H) (iota : H →L[ℝ] X)
  (hcov : ∀ L : X →L[ℝ] ℝ, HasSum (fun j => L (iota (e j)) ^ 2) (∫ v, L v ^ 2 ∂γ))

/-- From the two limits in Section 2.2, construct the weak derivative in
response coordinates with the same norm and the same higher Sobolev orders. -/
theorem hasGradient_of_columns {g : ℕ → X → Y} (hg : ∀ n, Cylindrical (g n))
    (hG : Tendsto (fun n => eLpNorm (g n - ⇑G) 2 (γ.map (m + ·))) atTop (𝓝 0))
    {B : Lp (lp (fun _ : κ => Y) 2) 2 (γ.map (m + ·))}
    (hB : Tendsto (fun n =>
      eLpNorm (hsColumns b e iota γ hcov ∘ fderiv ℝ (g n) - ⇑B) 2 (γ.map (m + ·)))
      atTop (𝓝 0)) :
    ∃ U, HasGradient m G U ∧ FieldsCorrespond B U := by
  obtain ⟨U, hU⟩ := (cylindrical_limits_iff b e iota γ hcov 2 _ hg).mp ⟨B, hB⟩
  obtain ⟨R, S, hr, hs, hR, hS⟩ := change_coordinates b e iota γ hcov
  exact ⟨U, (hasGradient_iff_response_limit m).mpr ⟨g, hg, hG, hU⟩,
    R, S, hr, hs, change_coordinates_limits b e iota γ hcov 2 _ hR hS hg hB hU⟩

/-- The domain of the graph is H¹ as defined by approximation of the
Hilbert–Schmidt columns of the classical derivative along the embedding. -/
theorem exists_hasGradient_iff_columns :
    (∃ U, HasGradient m G U) ↔
    ∃ g : ℕ → X → Y, (∀ n, Cylindrical (g n)) ∧
      Tendsto (fun n => eLpNorm (g n - ⇑G) 2 (γ.map (m + ·))) atTop (𝓝 0) ∧
      ∃ B : Lp (lp (fun _ : κ => Y) 2) 2 (γ.map (m + ·)),
        Tendsto (fun n =>
          eLpNorm (hsColumns b e iota γ hcov ∘ fderiv ℝ (g n) - ⇑B) 2 (γ.map (m + ·)))
          atTop (𝓝 0) := by
  constructor
  · rintro ⟨U, h⟩
    obtain ⟨g, hg, hG, hU⟩ := (hasGradient_iff_response_limit m).mp h
    exact ⟨g, hg, hG, (cylindrical_limits_iff b e iota γ hcov 2 _ hg).mpr ⟨U, hU⟩⟩
  · rintro ⟨g, hg, hG, B, hB⟩
    obtain ⟨U, p, _⟩ := hasGradient_of_columns m b e iota hcov hg hG hB
    exact ⟨U, p⟩

/-- The equivalent characterization of W^{1,4} uses an L⁴ limit of
the columns. The embedding L⁴ ⊂ L² holds for the finite input law. -/
theorem exists_hasGradient4_iff_columns :
    (∃ U, HasGradient4 m G U) ↔ MemLp G 4 (γ.map (m + ·)) ∧
    ∃ g : ℕ → X → Y, (∀ n, Cylindrical (g n)) ∧
      Tendsto (fun n => eLpNorm (g n - ⇑G) 4 (γ.map (m + ·))) atTop (𝓝 0) ∧
      ∃ B : Lp (lp (fun _ : κ => Y) 2) 4 (γ.map (m + ·)),
        Tendsto (fun n =>
          eLpNorm (hsColumns b e iota γ hcov ∘ fderiv ℝ (g n) - ⇑B) 4 (γ.map (m + ·)))
          atTop (𝓝 0) := by
  haveI : Fact (1 ≤ (4 : ℝ≥0∞)) := ⟨by norm_num⟩
  constructor
  · rintro ⟨U, h⟩
    obtain ⟨hv, hu, g, hg, hG, hU⟩ := (hasGradient4_iff_response_limit m).mp h
    refine ⟨hv, g, hg, hG, (cylindrical_limits_iff b e iota γ hcov 4 _ hg).mpr
      ⟨hu.toLp _, ?_⟩⟩
    exact hU.congr fun _ => eLpNorm_congr_ae (EventuallyEq.rfl.sub hu.coeFn_toLp.symm)
  · rintro ⟨hv, g, hg, hG, hB⟩
    obtain ⟨U, hU⟩ := (cylindrical_limits_iff b e iota γ hcov 4 _ hg).mp hB
    have hu := (Lp.memLp U).mono_exponent (by norm_num : (2 : ℝ≥0∞) ≤ 4)
    refine ⟨hu.toLp _, (hasGradient4_iff_response_limit m).mpr
      ⟨hv, (Lp.memLp U).ae_eq hu.coeFn_toLp.symm, g, hg, hG, ?_⟩⟩
    exact hU.congr fun _ => eLpNorm_congr_ae (EventuallyEq.rfl.sub hu.coeFn_toLp.symm)

end DIOL
