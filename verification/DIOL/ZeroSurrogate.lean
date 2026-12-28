import DIOL.Bias

/-!
# Sharpness for the zero surrogate (Appendix C.4)

The normalized deficit is a weighted average of secant slopes, of total mass
1/4. The finite and infinite limits use the same lower comparison. The
converse uses divergence of the finite differences of the derivative field.
-/

noncomputable section

open Set Filter Real Topology MeasureTheory

namespace DIOL

variable {H K : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [NormedAddCommGroup K] [InnerProductSpace ℝ K]
  {Z : ℝ → H} {D : H} {B f : ℝ → ℝ}

/-- The normalized deficit Δₜ/hₜ². -/
def normalizedDeficit (Z : ℝ → H) (D : H) (t : ℝ) : ℝ :=
  (‖D‖ ^ 2 - ‖Q Z t‖ ^ 2) / h t ^ 2

/-- Time corresponding to a given endpoint correlation. -/
def timeOf (r : ℝ) := -log r / 2

theorem timeOf_pos {r : ℝ} (hr : r ∈ Ioo (0 : ℝ) 1) : 0 < timeOf r :=
  div_pos (neg_pos.mpr (log_neg hr.1 hr.2)) (by norm_num)

theorem tendsto_timeOf : Tendsto timeOf (𝓝[<] 1) (𝓝[>] 0) := by
  refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
  · have hc : ContinuousAt timeOf 1 :=
      (continuousAt_log (by norm_num : (1 : ℝ) ≠ 0)).neg.div_const 2
    simpa [timeOf] using hc.tendsto.mono_left (nhdsWithin_le_nhds (s := Iio 1))
  · filter_upwards [Ioo_mem_nhdsLT (by norm_num : (0 : ℝ) < 1)] with r hr
    exact timeOf_pos hr

/-- The secant slope d(r) equals the energy of the centered FD of the derivative field. -/
theorem secant_energy {U : ℝ → K} (hu : HasCorrelation U U f)
    {r : ℝ} (hr : r ∈ Ioo (0 : ℝ) 1) :
    ‖Q U (timeOf r)‖ ^ 2 = (f 1 - f r) / (1 - r) := by
  rw [energy_eq_secant hu (timeOf_pos hr)]
  have he : a (timeOf r) = r := by
    unfold a timeOf
    rw [show -2 * (-log r / 2) = log r by ring, exp_log hr.1]
  rw [he]

namespace FirstOrder

variable (p : FirstOrder Z D B f)
include p

theorem normalized_eq {t : ℝ} (ht : 0 < t) :
    normalizedDeficit Z D t =
      (∫ r in a t..1, f 1 - f r) / (2 * (1 - a t) ^ 2) := by
  rw [normalizedDeficit, p.isometry, energy_eq_secant p.law ht, h_sq ht,
    p.step.integral_deficit (a_mem ht)]
  have := sub_pos.mpr (a_lt_one ht)
  field_simp

private theorem lower_comparison {b : ℝ}
    (hb : ∀ᶠ r in 𝓝[<] (1 : ℝ), b ≤ (f 1 - f r) / (1 - r)) :
    ∀ᶠ t in 𝓝[>] 0, b / 4 ≤ normalizedDeficit Z D t := by
  obtain ⟨l, hl, h⟩ := mem_nhdsLT_iff_exists_Ioo_subset.mp hb
  filter_upwards [self_mem_nhdsWithin, tendsto_a.eventually (Ioo_mem_nhdsLT hl)] with t ht ha
  have hi := intervalIntegrable_of_continuousOn (a_mem ht)
    (continuousOn_const (c := f 1) |>.sub p.step.continuous_next)
  have hlin : Continuous (fun r : ℝ => (1 - r) * b) := by fun_prop
  have he := intervalIntegral.integral_mono_on_of_le_Ioo (a_lt_one ht).le
    (hlin.intervalIntegrable _ _) hi (by
      intro r hr
      rw [mul_comm]
      exact (le_div_iff₀ (sub_pos.mpr hr.2)).mp (h ⟨ha.1.trans hr.1, hr.2⟩))
  rw [intervalIntegral.integral_mul_const, integral_deficit_linear] at he
  have := sub_pos.mpr (a_lt_one ht)
  rw [p.normalized_eq ht, le_div_iff₀ (by positivity)]
  linarith

/-- Exact leading coefficient under second-order regularity. U is the
rotated first derivative field and T its directional derivative. -/
theorem sharp_limit {U : ℝ → K} {T : K} {g : ℝ → ℝ} (p₂ : FirstOrder U T f g) :
    Tendsto (normalizedDeficit Z D) (𝓝[>] 0) (𝓝 (‖T‖ ^ 2 / 4)) := by
  apply tendsto_order.mpr
  constructor
  · intro b hb
    obtain ⟨c, hc, hc'⟩ := exists_between (show 4 * b < ‖T‖ ^ 2 by linarith)
    have he := (p₂.convergence.comp tendsto_timeOf).norm.pow 2
    have hl : ∀ᶠ r in 𝓝[<] (1 : ℝ), c ≤ (f 1 - f r) / (1 - r) := by
      filter_upwards [he.eventually (lt_mem_nhds hc'), Ioo_mem_nhdsLT
        (by norm_num : (0 : ℝ) < 1)] with r hr hmem
      rw [← secant_energy p₂.law hmem]
      exact le_of_lt hr
    exact (p.lower_comparison hl).mono fun _ hi => lt_of_lt_of_le (by linarith) hi
  · intro b hb
    filter_upwards [self_mem_nhdsWithin] with t ht
    have hh := h_pos ht
    apply lt_of_le_of_lt _ hb
    rw [normalizedDeficit, div_le_iff₀ (by positivity), p₂.isometry]
    linarith [(p.deficit ht p₂.step p₂.maximum).2]

/-- Divergence of the field differences forces the same behavior of
the normalized energy deficit. -/
theorem sharp_divergence {U : ℝ → K} (hu : HasCorrelation U U f)
    (ha : Tendsto (fun t => ‖Q U t‖) (𝓝[>] 0) atTop) :
    Tendsto (normalizedDeficit Z D) (𝓝[>] 0) atTop := by
  refine tendsto_atTop.2 fun b => ?_
  have hl : ∀ᶠ r in 𝓝[<] (1 : ℝ), 4 * b ≤ (f 1 - f r) / (1 - r) := by
    filter_upwards [(ha.comp tendsto_timeOf).eventually (eventually_ge_atTop (4 * b + 1)),
      Ioo_mem_nhdsLT (by norm_num : (0 : ℝ) < 1)] with r hr hmem
    rw [← secant_energy hu hmem]
    change 4 * b + 1 ≤ ‖Q U (timeOf r)‖ at hr
    nlinarith [sq_nonneg (‖Q U (timeOf r)‖ - 1)]
  exact (p.lower_comparison hl).mono fun _ hi => by linarith

open Asymptotics

/-- Convert the two possible limits of the deficit to a criterion on
the bias in the time variable, using h²/t → 4. -/
theorem bias_isBigO_iff {P : Prop}
    (finite : P → ∃ c, Tendsto (normalizedDeficit Z D) (𝓝[>] 0) (𝓝 c))
    (diverges : ¬ P → Tendsto (normalizedDeficit Z D) (𝓝[>] 0) atTop)
    (L : ℝ) {weight : ℝ} (hweight : 0 < weight) :
    (fun t => loss L weight (Q Z t) 0 - loss L weight D 0) =O[𝓝[>] 0] (fun t => t) ↔ P := by
  have he (t : ℝ) (ht : 0 < t) :
      ‖loss L weight (Q Z t) 0 - loss L weight D 0‖ / t =
        weight * (normalizedDeficit Z D t * (h t ^ 2 / t)) := by
    rw [Real.norm_eq_abs, p.zero_bias ht L hweight.le, normalizedDeficit]
    have := h_pos ht
    field_simp
  rw [isBigO_iff]
  constructor
  · rintro ⟨C, hC⟩
    by_contra hout
    have hdiv := diverges hout
    have hlim := (hdiv.atTop_mul_pos (by norm_num : (0 : ℝ) < 4)
      tendsto_h_sq_div_time).const_mul_atTop hweight
    obtain ⟨t, ht, h₁, h₂⟩ := (eventually_mem_nhdsWithin.and (hC.and
      (hlim.eventually (eventually_gt_atTop C)))).exists
    change 0 < t at ht
    rw [Real.norm_of_nonneg ht.le] at h₁
    rw [← he t ht] at h₂
    exact (not_lt_of_ge ((div_le_iff₀ ht).mpr h₁)) h₂
  · intro hp
    obtain ⟨c, hc⟩ := finite hp
    have hlim := (hc.mul tendsto_h_sq_div_time).const_mul weight
    refine ⟨weight * (c * 4) + 1, ?_⟩
    filter_upwards [self_mem_nhdsWithin, hlim.eventually (gt_mem_nhds
      (lt_add_one _))] with t ht hle
    change 0 < t at ht
    rw [Real.norm_of_nonneg ht.le, ← div_le_iff₀ ht, he t ht]
    exact le_of_lt hle

end FirstOrder
end DIOL
