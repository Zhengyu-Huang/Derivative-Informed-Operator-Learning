import DIOL.FiniteDifference

/-!
# Population bias (Appendix C.3)

In the mean-square space, D and S denote the weak directional derivatives of
the target operator and the surrogate. The output error is common to the two
losses. Only the energy deficit and one mixed correlation remain.
-/

noncomputable section

open Set Real Filter Topology
open scoped RealInnerProductSpace

namespace DIOL

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- Population loss with output term L, weight λ and directional responses U, S. -/
def loss (L weight : ℝ) (U S : H) : ℝ := L + weight * ‖U - S‖ ^ 2

variable {Z : ℝ → H} {D S : H} {B f g b c : ℝ → ℝ} {t : ℝ}

theorem FirstOrder.population_consistency (p : FirstOrder Z D B f) (L weight : ℝ) (S : H) :
    Tendsto (fun t => loss L weight (Q Z t) S) (𝓝[>] 0) (𝓝 (loss L weight D S)) :=
  tendsto_const_nhds.add (tendsto_const_nhds.mul
    ((p.convergence.sub tendsto_const_nhds).norm.pow 2))

/-- The mixed correlation b and its derivative c refer to the two operators.
For the Sobolev loss, b(1) is their derivative inner product. -/
theorem bias_identity (ht : 0 < t) (L weight : ℝ)
    (hm : ∀ s, ⟪S, Z s⟫ = sin s * b (cos s)) (hd : ⟪S, D⟫ = b 1)
    (hb : CorrelationStep b c) :
    loss L weight (Q Z t) S - loss L weight D S =
      weight * (-(‖D‖ ^ 2 - ‖Q Z t‖ ^ 2) + 2 * ∫ r in q t..1, c r) := by
  unfold loss
  rw [norm_sub_sq_real, norm_sub_sq_real, real_inner_comm S (Q Z t), real_inner_comm S D,
    mixed_of_test ht hm, hd, ← hb.integral (q_mem ht)]
  ring

/-- Explicit population bias bound for all positive times. K bounds the mixed
second derivative correlation by the product of the two L² norms. -/
theorem FirstOrder.bias_bound (p : FirstOrder Z D B f)
    (ht : 0 < t) (L : ℝ) {weight K : ℝ} (hw : 0 ≤ weight)
    (h₂ : CorrelationStep f g) (hg : MaxAtOne g)
    (hm : ∀ s, ⟪S, Z s⟫ = sin s * b (cos s)) (hd : ⟪S, D⟫ = b 1)
    (hb : CorrelationStep b c) (hK : ∀ r ∈ Icc (0 : ℝ) 1, |c r| ≤ K) :
    |loss L weight (Q Z t) S - loss L weight D S| ≤
      weight * (g 1 / 4 + K / 2) * h t ^ 2 := by
  obtain ⟨hlo, hhi⟩ := p.deficit ht h₂ hg
  have hK₀ := (abs_nonneg _).trans (hK 1 (right_mem_Icc.mpr zero_le_one))
  have hx := hb.abs_sub_le hK (q_mem ht)
  have hu := mul_le_mul_of_nonneg_right (one_sub_q_le ht) hK₀
  rw [bias_identity ht L weight hm hd hb, ← hb.integral (q_mem ht),
    abs_mul, abs_of_nonneg hw, mul_assoc]
  apply mul_le_mul_of_nonneg_left _ hw
  rw [abs_le] at hx ⊢
  constructor <;> linarith

/-- When the surrogate vanishes the entire bias comes from the energy deficit. -/
theorem FirstOrder.zero_bias (p : FirstOrder Z D B f)
    (ht : 0 < t) (L : ℝ) {weight : ℝ} (hw : 0 ≤ weight) :
    |loss L weight (Q Z t) 0 - loss L weight D 0| = weight * (‖D‖ ^ 2 - ‖Q Z t‖ ^ 2) := by
  simp only [loss, sub_zero, add_sub_add_left_eq_sub, ← mul_sub, abs_mul, abs_of_nonneg hw]
  rw [abs_of_nonpos (sub_nonpos.mpr (p.stability ht)), neg_sub]

end DIOL
