import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Parameters of the centered Ornstein–Uhlenbeck finite difference

The endpoint correlation is `a t`. The correlation of the rescaled midpoint with
either endpoint is `q t`. The angle `α t` parametrizes the curve in Remark 3.2.
-/

noncomputable section

open Real Filter Topology

namespace DIOL

/-- Correlation of the two endpoints. -/
def a (t : ℝ) : ℝ := exp (-2 * t)

/-- Scale of the difference of the endpoints. -/
def h (t : ℝ) : ℝ := √(2 * (1 - a t))

/-- Scale of the arithmetic midpoint about the mean. -/
def q (t : ℝ) : ℝ := √((1 + a t) / 2)

/-- Angle subtended by one endpoint and the rescaled midpoint. -/
def α (t : ℝ) : ℝ := arcsin (h t / 2)

variable {t : ℝ}

theorem a_pos (t : ℝ) : 0 < a t := exp_pos _

theorem a_lt_one (ht : 0 < t) : a t < 1 :=
  exp_lt_one_iff.mpr (by linarith)

theorem q_pos (t : ℝ) : 0 < q t := by
  have := a_pos t
  unfold q
  positivity

theorem q_sq (t : ℝ) : q t ^ 2 = (1 + a t) / 2 := by
  have := a_pos t
  exact sq_sqrt (by positivity)

theorem q_lt_one (ht : 0 < t) : q t < 1 := by
  nlinarith [q_sq t, a_lt_one ht]

theorem h_pos (ht : 0 < t) : 0 < h t :=
  sqrt_pos.2 (mul_pos (by norm_num) (sub_pos.mpr (a_lt_one ht)))

theorem h_sq (ht : 0 < t) : h t ^ 2 = 2 * (1 - a t) :=
  sq_sqrt (by linarith [a_lt_one ht])

theorem sin_α (ht : 0 < t) : sin (α t) = h t / 2 := by
  apply sin_arcsin
  · linarith [h_pos ht]
  · nlinarith [h_sq ht, a_pos t]

theorem cos_α (ht : 0 < t) : cos (α t) = q t := by
  unfold α q
  rw [cos_arcsin]
  congr 1
  nlinarith [h_sq ht]

theorem cos_two_α (ht : 0 < t) : cos (2 * α t) = a t := by
  rw [cos_two_mul, cos_α ht, q_sq]
  ring

/-- The scale of the mixed term in the bias bound. -/
theorem one_sub_q (ht : 0 < t) : 1 - q t = h t ^ 2 / (4 * (1 + q t)) := by
  have := q_pos t
  apply (eq_div_iff (by positivity : (4 : ℝ) * (1 + q t) ≠ 0)).2
  nlinarith [q_sq t, h_sq ht]

theorem one_sub_q_le (ht : 0 < t) : 1 - q t ≤ h t ^ 2 / 4 := by
  nlinarith [q_sq t, h_sq ht, mul_nonneg (q_pos t).le (sub_nonneg.mpr (q_lt_one ht).le)]

/-- Cancellation of the linear term in the mean-square error, Appendix B.2. -/
theorem centering (t : ℝ) : 2 * (1 - q t) - (1 - a t) / 2 = (1 - q t) ^ 2 := by
  nlinarith [q_sq t]

theorem tendsto_a : Tendsto a (𝓝[>] 0) (𝓝[<] 1) := by
  have hc : Continuous a := by unfold a; fun_prop
  refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
  · simpa [a] using (hc.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
  · exact eventually_mem_nhdsWithin.mono fun _ ht => a_lt_one ht

theorem tendsto_q : Tendsto q (𝓝[>] 0) (𝓝[<] 1) := by
  have hc : Continuous q := by unfold q a; fun_prop
  refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
  · have h0 : q 0 = 1 := by norm_num [q, a]
    rw [← h0]
    exact (hc.tendsto 0).mono_left nhdsWithin_le_nhds
  · exact eventually_mem_nhdsWithin.mono fun _ ht => q_lt_one ht

/-- The conversion between the step-size and time parametrizations. -/
theorem tendsto_h_sq_div_time : Tendsto (fun t => h t ^ 2 / t) (𝓝[>] 0) (𝓝 4) := by
  have hd : HasDerivAt (fun t : ℝ => 2 * (1 - exp (-2 * t))) 4 0 := by
    have hd := (((((hasDerivAt_id' (0 : ℝ)).const_mul (-2)).exp).const_sub 1).const_mul 2)
    norm_num at hd ⊢
    exact hd
  apply hd.tendsto_slope_zero_right.congr'
  filter_upwards [self_mem_nhdsWithin] with t ht
  rw [h_sq ht]
  simp [a, div_eq_mul_inv, mul_comm]

end DIOL
