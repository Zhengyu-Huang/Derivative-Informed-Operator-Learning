import DIOL.MomentControl

/-!
# Approximation in the W^{1,4} norm

Both components of the approximating sequence converge in L⁴. Since the
input law is a probability measure, these limits also identify the L²
derivative. A tail of the approximating sequence has uniformly bounded
fourth moments.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

namespace DIOL

variable {X Y V : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  [NormedAddCommGroup V] [InnerProductSpace ℝ V]
  {γ : Measure X} [IsGaussian γ] (m : X)

/-- Approximation of the operator G and the derivative field U in L⁴.
The arguments use their L² classes to match the weak derivative relation. -/
def W14 (J : V →ₗᵢ[ℝ] Lp Y 2 γ) (G : Lp Y 2 (γ.map (m + ·)))
    (U : Lp V 2 (γ.map (m + ·))) : Prop :=
  MemLp G 4 (γ.map (m + ·)) ∧ MemLp U 4 (γ.map (m + ·)) ∧
  ∃ (Gₙ : ℕ → Lp Y 2 (γ.map (m + ·))) (Uₙ : ℕ → Lp V 2 (γ.map (m + ·))),
    Tendsto (fun n => eLpNorm (⇑(Gₙ n) - ⇑G) 4 (γ.map (m + ·))) atTop (𝓝 0) ∧
    Tendsto (fun n => eLpNorm (⇑(Uₙ n) - ⇑U) 4 (γ.map (m + ·))) atTop (𝓝 0) ∧
    ∀ n, ∃ d, SmoothData m J (Gₙ n) (Uₙ n) d

theorem tendsto_L2_of_L4 {Ω E : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] [NormedAddCommGroup E] {Fₙ : ℕ → Lp E 2 μ} {F : Lp E 2 μ}
    (h : Tendsto (fun n => eLpNorm (⇑(Fₙ n) - ⇑F) 4 μ) atTop (𝓝 0)) :
    Tendsto Fₙ atTop (𝓝 F) := by
  apply (Lp.tendsto_Lp_iff_tendsto_eLpNorm' Fₙ F).mpr
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h (fun _ => bot_le)
    (fun n => eLpNorm_le_eLpNorm_of_exponent_le (by norm_num)
      ((Lp.aestronglyMeasurable (Fₙ n)).sub (Lp.aestronglyMeasurable F)))

variable {J : V →ₗᵢ[ℝ] Lp Y 2 γ} {G : Lp Y 2 (γ.map (m + ·))} {U : Lp V 2 (γ.map (m + ·))}

omit [SecondCountableTopology X] [CompleteSpace X] in
/-- The uniform fourth-moment hypothesis for the sampling bound follows
from convergence in the Sobolev norm. -/
theorem W14.fourthApproximation (h : W14 m J G U) : FourthApproximation m J G U := by
  obtain ⟨hg, hu, Gₙ, Uₙ, hG, hU, hs⟩ := h
  haveI : IsProbabilityMeasure (γ.map (m + ·)) :=
    Measure.isProbabilityMeasure_map (by fun_prop)
  obtain ⟨N, hN⟩ := eventually_atTop.mp (hU.eventually (gt_mem_nhds zero_lt_one))
  let C := 1 + eLpNorm U 4 (γ.map (m + ·))
  have hc : C < ⊤ := ENNReal.add_lt_top.mpr ⟨ENNReal.one_lt_top, hu.eLpNorm_lt_top⟩
  refine ⟨hg, fun n => Gₙ (n + N), fun n => Uₙ (n + N), C.toReal ^ 4,
    (tendsto_L2_of_L4 hG).comp (tendsto_add_atTop_nat N),
    (tendsto_L2_of_L4 hU).comp (tendsto_add_atTop_nat N),
    fun n => ⟨hs _, ?_⟩⟩
  apply fourthBound_of_radius (Lp.aestronglyMeasurable _) ENNReal.toReal_nonneg
  rw [ENNReal.ofReal_toReal hc.ne]
  have hb := eLpNorm_add_le ((Lp.aestronglyMeasurable (Uₙ (n + N))).sub hu.aestronglyMeasurable)
    hu.aestronglyMeasurable (by norm_num : (1 : ℝ≥0∞) ≤ 4)
  rw [sub_add_cancel] at hb
  exact hb.trans (add_le_add_right (hN (n + N) (Nat.le_add_left _ _)).le _)

/-- Existence of the L² directional derivative for a W^{1,4} operator. -/
theorem W14.exists_directional [CompleteSpace Y] (hγ : ∫ x, id x ∂γ = 0)
    (h : W14 m J G U) : ∃ D, WeakDerivative m J G U D := by
  obtain ⟨_, _, _, _, hg, hu, hs⟩ := h
  haveI : IsProbabilityMeasure (γ.map (m + ·)) :=
    Measure.isProbabilityMeasure_map (by fun_prop)
  exact DIOL.exists_directional hγ m (tendsto_L2_of_L4 hg) (tendsto_L2_of_L4 hu) hs

end DIOL
