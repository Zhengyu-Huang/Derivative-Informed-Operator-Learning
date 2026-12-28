import DIOL.SobolevGraph
import DIOL.W14

/-!
# Cylindrical approximation in W^{1,4}

The operator and its derivative are represented in the same L² spaces as
in the definition of the Sobolev graph. The stronger approximation norm
gives fourth-moment bounds and implies membership in the L² graph.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology

namespace DIOL

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] {γ : Measure X} [IsGaussian γ] (m : X)

/-- Membership in W^{1,4} with weak derivative U, by smooth cylindrical
approximation in both L⁴ norms. -/
def HasGradient4 (G : Lp Y 2 (γ.map (m + ·))) (U : Lp (Lp Y 2 γ) 2 (γ.map (m + ·))) : Prop :=
  MemLp G 4 (γ.map (m + ·)) ∧ MemLp U 4 (γ.map (m + ·)) ∧
    ∃ (Gₙ : ℕ → Lp Y 2 (γ.map (m + ·))) (Uₙ : ℕ → Lp (Lp Y 2 γ) 2 (γ.map (m + ·))),
      Tendsto (fun n => eLpNorm (⇑(Gₙ n) - ⇑G) 4 (γ.map (m + ·))) atTop (𝓝 0) ∧
      Tendsto (fun n => eLpNorm (⇑(Uₙ n) - ⇑U) 4 (γ.map (m + ·))) atTop (𝓝 0) ∧
      ∀ n, (Gₙ n, Uₙ n) ∈ cylindricalGraph m γ Y

variable {G : Lp Y 2 (γ.map (m + ·))} {U : Lp (Lp Y 2 γ) 2 (γ.map (m + ·))}

theorem HasGradient4.toW14 (p : HasGradient4 m G U) : W14 m LinearIsometry.id G U := by
  obtain ⟨hg, hu, Gₙ, Uₙ, hG, hU, hc⟩ := p
  exact ⟨hg, hu, Gₙ, Uₙ, hG, hU, fun n => smoothData_of_cylindrical m (hc n)⟩

/-- On the input probability space, the L⁴ approximation also converges in L². -/
theorem HasGradient4.toHasGradient (p : HasGradient4 m G U) : HasGradient m G U := by
  obtain ⟨_, _, Gₙ, Uₙ, hG, hU, hc⟩ := p
  haveI : IsProbabilityMeasure (γ.map (m + ·)) :=
    Measure.isProbabilityMeasure_map (by fun_prop)
  exact (hasGradient_iff m).mpr ⟨Gₙ, Uₙ, tendsto_L2_of_L4 hG, tendsto_L2_of_L4 hU, hc⟩

end DIOL
