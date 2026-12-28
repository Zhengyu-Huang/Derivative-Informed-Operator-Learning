import DIOL.Estimates

/-!
# Stability and convergence of centered finite differences

The variables Z and D denote the rotated output and its weak directional
derivative in the mean-square space. The first two correlations B and f are
those of the output and of its derivative field. The estimates below are
pointwise in positive t, with explicit constants.
-/

noncomputable section

open Set Real Filter Topology
open scoped RealInnerProductSpace

namespace DIOL

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- First-order data for Lemma 3.1. The test is the linear-response identity
before taking the difference of the two endpoints. -/
structure FirstOrder (Z : ℝ → H) (D : H) (B f : ℝ → ℝ) : Prop where
  law : HasCorrelation Z Z B
  step : CorrelationStep B f
  test : ∀ s, ⟪D, Z s⟫ = sin s * f (cos s)
  isometry : ‖D‖ ^ 2 = f 1
  maximum : MaxAtOne f

variable {Z : ℝ → H} {D : H} {B f g k : ℝ → ℝ} {t : ℝ}

theorem a_mem (ht : 0 < t) : a t ∈ Icc (0 : ℝ) 1 := ⟨(a_pos t).le, (a_lt_one ht).le⟩

theorem q_mem (ht : 0 < t) : q t ∈ Icc (0 : ℝ) 1 := ⟨(q_pos t).le, (q_lt_one ht).le⟩

namespace FirstOrder

variable (c : FirstOrder Z D B f)
include c

/-- The squared FD norm equals the average derivative correlation in (B.5). -/
theorem energy (ht : 0 < t) :
    ‖Q Z t‖ ^ 2 = (∫ r in a t..1, f r) / (1 - a t) := by
  rw [energy_eq_secant c.law ht, c.step.integral (a_mem ht)]

/-- The stability constant in Lemma 3.1 is one. -/
theorem stability (ht : 0 < t) : ‖Q Z t‖ ^ 2 ≤ ‖D‖ ^ 2 := by
  rw [energy_eq_secant c.law ht, c.isometry, div_le_iff₀ (sub_pos.mpr (a_lt_one ht)), mul_comm]
  exact c.step.deficit_le c.maximum (a_mem ht)

/-- Energy, directional derivative and mixed term in (B.7). -/
theorem error_sq (ht : 0 < t) :
    ‖Q Z t - D‖ ^ 2 = (B 1 - B (a t)) / (1 - a t) + f 1 - 2 * f (q t) := by
  rw [norm_sub_sq_real, real_inner_comm, mixed_of_test ht c.test, c.isometry,
    energy_eq_secant c.law ht]
  ring

theorem error_sq_le (ht : 0 < t) : ‖Q Z t - D‖ ^ 2 ≤ 2 * (f 1 - f (q t)) := by
  rw [norm_sub_sq_real, real_inner_comm, mixed_of_test ht c.test]
  linarith [c.stability ht, c.isometry]

/-- Strong convergence in the mean-square space as t decreases to zero. -/
theorem convergence : Tendsto (Q Z) (𝓝[>] 0) (𝓝 D) := by
  have hq : Tendsto q (𝓝[>] 0) (𝓝[Icc (0 : ℝ) 1] 1) :=
    tendsto_nhdsWithin_iff.mpr ⟨tendsto_nhdsWithin_iff.mp tendsto_q |>.1,
      eventually_mem_nhdsWithin.mono fun _ ht => q_mem ht⟩
  have hf := (c.step.continuous_next 1 (right_mem_Icc.mpr zero_le_one)).tendsto.comp hq
  have hu : Tendsto (fun t => 2 * (f 1 - f (q t))) (𝓝[>] 0) (𝓝 0) := by
    simpa [Function.comp_def] using (tendsto_const_nhds (x := (2 : ℝ))).mul
      ((tendsto_const_nhds (x := f 1)).sub hf)
  have he : Tendsto (fun t => ‖Q Z t - D‖ ^ 2) (𝓝[>] 0) (𝓝 0) :=
    tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hu
      (Eventually.of_forall fun _ => sq_nonneg _)
      (eventually_mem_nhdsWithin.mono fun _ ht => c.error_sq_le ht)
  apply tendsto_iff_norm_sub_tendsto_zero.mpr
  simpa only [sqrt_sq (norm_nonneg _), sqrt_zero] using he.sqrt

/-- The H² rate, with g the second derivative correlation. -/
theorem first_order_rate (ht : 0 < t) (c₂ : CorrelationStep f g) (hg : MaxAtOne g) :
    ‖Q Z t - D‖ ^ 2 ≤ 2 * (1 - q t) * g 1 := by
  linarith [c.error_sq_le ht, c₂.deficit_le hg (q_mem ht)]

/-- The H³ rate. The two terms are both of order h⁴ in squared norm. -/
theorem second_order_rate (ht : 0 < t) (c₂ : CorrelationStep f g)
    (c₃ : CorrelationStep g k) (hg : MaxAtOne g) (hk : MaxAtOne k) :
    ‖Q Z t - D‖ ^ 2 ≤ (1 - q t) ^ 2 * g 1 + h t ^ 4 / 24 * k 1 := by
  have hi := c.step.integrated_remainder_le c₂ c₃ hk (a_mem ht)
  have he : (B 1 - B (a t)) / (1 - a t) ≤
      f 1 - (1 - a t) / 2 * g 1 + (1 - a t) ^ 2 / 6 * k 1 := by
    rw [div_le_iff₀ (sub_pos.mpr (a_lt_one ht))]
    linarith
  rw [c.error_sq ht, show h t ^ 4 = (h t ^ 2) ^ 2 by ring, h_sq ht, ← centering]
  linarith [c₂.deficit_le hg (q_mem ht)]

/-- The energy deficit Δ is the only population bias term for the zero surrogate. -/
theorem deficit (ht : 0 < t) (c₂ : CorrelationStep f g) (hg : MaxAtOne g) :
    0 ≤ ‖D‖ ^ 2 - ‖Q Z t‖ ^ 2 ∧ ‖D‖ ^ 2 - ‖Q Z t‖ ^ 2 ≤ h t ^ 2 / 4 * g 1 := by
  refine ⟨sub_nonneg.mpr (c.stability ht), ?_⟩
  rw [c.isometry, energy_eq_secant c.law ht, h_sq ht, sub_le_comm,
    le_div_iff₀ (sub_pos.mpr (a_lt_one ht))]
  linarith [c.step.remainder_le c₂ hg (a_mem ht)]

end FirstOrder

end DIOL
