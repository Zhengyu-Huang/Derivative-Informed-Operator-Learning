import DIOL.Correlation
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

/-!
# Integral estimates for the finite-difference error

A correlation of a field with itself is largest at unit correlation.
Applying the integral identity successively to the field and its derivatives
controls the deficit and its first-order remainder.
-/

noncomputable section

open Real Set MeasureTheory
open scoped RealInnerProductSpace

namespace DIOL

/-- Maximum at identical inputs. -/
def MaxAtOne (f : ℝ → ℝ) : Prop := ∀ r ∈ Icc (0 : ℝ) 1, f r ≤ f 1

variable {B f g : ℝ → ℝ}

theorem HasCorrelation.maxAtOne {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    {Z : ℝ → H} (hc : HasCorrelation Z Z f) : MaxAtOne f := by
  intro r hr
  have hn : ∀ s, ‖Z s‖ ^ 2 = f 1 := by
    intro s
    rw [← real_inner_self_eq_norm_sq, hc s s, sub_self, cos_zero]
  have hp := sq_nonneg ‖Z 0 - Z (arccos r)‖
  rw [norm_sub_sq_real, hn, hn, hc 0 _, sub_zero,
    cos_arccos (by linarith [hr.1]) hr.2] at hp
  linarith

theorem intervalIntegrable_of_continuousOn {r : ℝ} (hr : r ∈ Icc (0 : ℝ) 1)
    (hf : ContinuousOn f (Icc 0 1)) : IntervalIntegrable f volume r 1 :=
  ContinuousOn.intervalIntegrable_of_Icc hr.2 (hf.mono (Icc_subset_Icc hr.1 le_rfl))

/-- A uniform upper bound on the next correlation bounds the increment. -/
theorem CorrelationStep.sub_le (c : CorrelationStep B f) {r M : ℝ}
    (hr : r ∈ Icc (0 : ℝ) 1) (hM : ∀ u ∈ Icc r 1, f u ≤ M) :
    B 1 - B r ≤ (1 - r) * M := by
  rw [c.integral hr]
  simpa only [intervalIntegral.integral_const, smul_eq_mul] using
    intervalIntegral.integral_mono_on hr.2
      (intervalIntegrable_of_continuousOn hr c.continuous_next)
      (intervalIntegrable_const (c := M)) hM

theorem CorrelationStep.deficit_le (c : CorrelationStep B f) (hf : MaxAtOne f)
    {r : ℝ} (hr : r ∈ Icc (0 : ℝ) 1) : B 1 - B r ≤ (1 - r) * f 1 :=
  c.sub_le hr fun u hu => hf u ⟨hr.1.trans hu.1, hu.2⟩

theorem CorrelationStep.abs_sub_le (c : CorrelationStep B f) {M r : ℝ}
    (hf : ∀ u ∈ Icc (0 : ℝ) 1, |f u| ≤ M) (hr : r ∈ Icc (0 : ℝ) 1) :
    |B 1 - B r| ≤ (1 - r) * M := by
  rw [c.integral hr]
  apply (intervalIntegral.abs_integral_le_integral_abs hr.2).trans
  have hb : ∀ u ∈ Icc r 1, |f u| ≤ M := fun u hu => hf u ⟨hr.1.trans hu.1, hu.2⟩
  simpa only [intervalIntegral.integral_const, smul_eq_mul] using
    intervalIntegral.integral_mono_on hr.2
      (intervalIntegrable_of_continuousOn hr c.continuous_next.abs)
      (intervalIntegrable_const (c := M)) hb

theorem integral_deficit_linear (r : ℝ) :
    (∫ u in r..1, 1 - u) = (1 - r) ^ 2 / 2 := by
  rw [intervalIntegral.integral_sub intervalIntegrable_const
      ((continuous_id' : Continuous (fun x : ℝ => x)).intervalIntegrable _ _),
    intervalIntegral.integral_const, integral_id]
  simp only [smul_eq_mul]
  ring

theorem integral_deficit_sq (r : ℝ) :
    (∫ u in r..1, (1 - u) ^ 2) = (1 - r) ^ 3 / 3 := by
  have hd : ∀ x ∈ uIcc r 1, HasDerivAt (fun u : ℝ => -(1 - u) ^ 3 / 3) ((1 - x) ^ 2) x := by
    intro x _
    convert ((((hasDerivAt_id' x).const_sub 1).pow 3).neg.div_const 3) using 1
    ring
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd
    (by exact (by fun_prop : Continuous (fun u : ℝ => (1 - u) ^ 2)).intervalIntegrable _ _)]
  ring

/-- Integral of the deficit. No differentiability at 1 is needed. -/
theorem CorrelationStep.integral_deficit (c : CorrelationStep B f) {r : ℝ}
    (hr : r ∈ Icc (0 : ℝ) 1) :
    (∫ u in r..1, f 1 - f u) = (1 - r) * f 1 - (B 1 - B r) := by
  rw [intervalIntegral.integral_sub intervalIntegrable_const
    (intervalIntegrable_of_continuousOn hr c.continuous_next),
    intervalIntegral.integral_const, smul_eq_mul, c.integral hr]

theorem CorrelationStep.remainder_le (c : CorrelationStep B f) (c' : CorrelationStep f g)
    (hg : MaxAtOne g) {r : ℝ} (hr : r ∈ Icc (0 : ℝ) 1) :
    (1 - r) * f 1 - (B 1 - B r) ≤ (1 - r) ^ 2 / 2 * g 1 := by
  rw [← c.integral_deficit hr, ← integral_deficit_linear, ← intervalIntegral.integral_mul_const]
  apply intervalIntegral.integral_mono_on hr.2
    (intervalIntegrable_of_continuousOn hr (continuousOn_const.sub c.continuous_next))
    ((by fun_prop : Continuous (fun u : ℝ => (1 - u) * g 1)).intervalIntegrable _ _)
  exact fun u hu => c'.deficit_le hg ⟨hr.1.trans hu.1, hu.2⟩

/-- Integrating the quadratic remainder gives the factor 1/6, hence 1/24
after replacing 1 − a by h²/2. -/
theorem CorrelationStep.integrated_remainder_le {k : ℝ → ℝ}
    (c : CorrelationStep B f) (c' : CorrelationStep f g) (c'' : CorrelationStep g k)
    (hk : MaxAtOne k) {r : ℝ} (hr : r ∈ Icc (0 : ℝ) 1) :
    (1 - r) ^ 2 / 2 * g 1 - ((1 - r) * f 1 - (B 1 - B r)) ≤
      (1 - r) ^ 3 / 6 * k 1 := by
  have hleft : Continuous (fun u : ℝ => (1 - u) * g 1) := by fun_prop
  have hright : Continuous (fun u : ℝ => (1 - u) ^ 2 * (k 1 / 2)) := by fun_prop
  have hd := intervalIntegrable_of_continuousOn hr
    (continuousOn_const (c := f 1) |>.sub c.continuous_next)
  have bound : ∀ u ∈ Icc r 1, (1 - u) * g 1 - (f 1 - f u) ≤ (1 - u) ^ 2 * (k 1 / 2) := by
    intro u hu
    linarith [c'.remainder_le c'' hk (show u ∈ Icc (0 : ℝ) 1 from ⟨hr.1.trans hu.1, hu.2⟩)]
  have hp := intervalIntegral.integral_mono_on hr.2
    ((hleft.intervalIntegrable _ _).sub hd) (hright.intervalIntegrable _ _) bound
  simp only [intervalIntegral.integral_sub (hleft.intervalIntegrable r 1) hd,
    intervalIntegral.integral_mul_const, integral_deficit_sq, integral_deficit_linear,
    c.integral_deficit hr] at hp
  linarith

end DIOL
