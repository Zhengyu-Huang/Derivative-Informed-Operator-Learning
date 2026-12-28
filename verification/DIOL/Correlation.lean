import DIOL.Parameters
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.SpecialFunctions.Trigonometric.InverseDeriv
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Differentiating Gaussian correlations (Appendix B.1)

Work in a real Hilbert space of square-integrable random variables. A curve Z
represents the output at a rotated input. In this formulation the hypotheses on
differentiability are in mean square. No pointwise derivative at a Gaussian
direction outside the Cameron–Martin space is needed.
-/

noncomputable section

open Real Set Filter Topology MeasureTheory
open scoped RealInnerProductSpace

namespace DIOL

/-- One application of differentiation to a correlation B with derivative f.
Only the interior derivative is required. -/
structure CorrelationStep (B f : ℝ → ℝ) : Prop where
  continuous : ContinuousOn B (Icc 0 1)
  continuous_next : ContinuousOn f (Icc 0 1)
  deriv : ∀ r ∈ Ioo (0 : ℝ) 1, HasDerivAt B (f r) r

variable {B f : ℝ → ℝ}

/-- Integrate up to correlation one without requiring a derivative at that endpoint. -/
theorem CorrelationStep.integral (c : CorrelationStep B f) {r : ℝ} (hr : r ∈ Icc (0 : ℝ) 1) :
    B 1 - B r = ∫ u in r..1, f u := by
  have sub := Icc_subset_Icc hr.1 (le_refl (1 : ℝ))
  exact (intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le hr.2
    (c.continuous.mono sub) (fun x hx => c.deriv x ⟨hr.1.trans_lt hx.1, hx.2⟩)
    (ContinuousOn.intervalIntegrable_of_Icc hr.2 (c.continuous_next.mono sub))).symm

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- The rotation of the two independent directions in the proof of (B.3). W is the test
response in the perpendicular direction, U the rotated output. -/
theorem linear_test_of_rotation {W U : ℝ → H} {V T : H}
    (hW : HasDerivAt W (-V) 0) (hU : HasDerivAt U T 0)
    (hzero : ∀ s, ⟪W s, U s⟫ = 0) :
    ⟪V, U 0⟫ = ⟪W 0, T⟫ := by
  have hz : HasDerivAt (fun s => ⟪W s, U s⟫) 0 0 :=
    (hasDerivAt_const (0 : ℝ) (0 : ℝ)).congr_of_eventuallyEq (Eventually.of_forall hzero)
  have heq := (hW.inner ℝ hU).unique hz
  rw [inner_neg_left] at heq
  linarith

/-- Stationarity expressed through the correlation of two rotated inputs. -/
def HasCorrelation (F G : ℝ → H) (B : ℝ → ℝ) : Prop :=
  ∀ s u, ⟪F s, G u⟫ = B (cos (u - s))

/-- Differentiate the first input while fixing the second. The substitution
s = arccos r₀ - arccos r uses only interior values of r. -/
theorem correlationStep_of_rotation {F G : ℝ → H} {D : H}
    (hB : HasCorrelation F G B) (hF : HasDerivAt F D 0) (hG : Continuous G)
    (htest : ∀ s, ⟪D, G s⟫ = sin s * f (cos s))
    (hf : ContinuousOn f (Icc 0 1)) : CorrelationStep B f := by
  refine ⟨?_, hf, ?_⟩
  · have hc : Continuous (fun r => ⟪F 0, G (arccos r)⟫) :=
      continuous_const.inner (hG.comp continuous_arccos)
    apply hc.continuousOn.congr
    intro r hr
    simp only [hB 0 (arccos r), sub_zero, cos_arccos (by linarith [hr.1] : -1 ≤ r) hr.2]
  intro r hr
  have hr₁ : -1 < r := by linarith [hr.1]
  have hb : 0 < √(1 - r ^ 2) := sqrt_pos.mpr (by nlinarith [hr.1, hr.2])
  have hs : HasDerivAt (fun x => arccos r - arccos x) (1 / √(1 - r ^ 2)) r := by
    simpa using (hasDerivAt_arccos hr₁.ne' hr.2.ne).const_sub (arccos r)
  have hD := hF.inner ℝ (hasDerivAt_const (0 : ℝ) (G (arccos r)))
  rw [inner_zero_right, zero_add, htest, sin_arccos, cos_arccos hr₁.le hr.2.le] at hD
  have hcomp := HasDerivAt.comp r
    (h := fun x => arccos r - arccos x)
    (h₂ := fun s => ⟪F s, G (arccos r)⟫)
    (h₂' := √(1 - r ^ 2) * f r) (by simpa using hD) hs
  rw [show √(1 - r ^ 2) * f r * (1 / √(1 - r ^ 2)) = f r by field_simp] at hcomp
  apply hcomp.congr_of_eventuallyEq
  filter_upwards [Ioo_mem_nhds hr₁ hr.2] with x hx
  simp only [Function.comp_apply, hB _ (arccos r), sub_sub_cancel, cos_arccos hx.1.le hx.2.le]

/-- The centered finite difference, viewed as one vector in mean square. -/
def Q {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (Z : ℝ → E) (t : ℝ) : E :=
  (h t)⁻¹ • (Z (α t) - Z (-α t))

/-- The mixed term (B.6) follows from (B.3) at the two endpoints. -/
theorem mixed_of_test {Z : ℝ → H} {D : H} {t : ℝ} (ht : 0 < t)
    (htest : ∀ s, ⟪D, Z s⟫ = sin s * f (cos s)) :
    ⟪D, Q Z t⟫ = f (q t) := by
  rw [Q, real_inner_smul_right, inner_sub_right, htest, htest, sin_neg, cos_neg,
    cos_α ht, sin_α ht]
  have := h_pos ht
  field_simp
  ring

/-- Energy identity (B.5), including its secant quotient representation. -/
theorem energy_eq_secant {Z : ℝ → H} (hB : HasCorrelation Z Z B) {t : ℝ} (ht : 0 < t) :
    ‖Q Z t‖ ^ 2 = (B 1 - B (a t)) / (1 - a t) := by
  have hn : ∀ s, ‖Z s‖ ^ 2 = B 1 := by
    intro s
    rw [← real_inner_self_eq_norm_sq, hB, sub_self, cos_zero]
  rw [Q, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, inv_pow, h_sq ht,
    norm_sub_sq_real, hn, hn, real_inner_comm, hB, sub_neg_eq_add, ← two_mul, cos_two_α ht]
  have := sub_pos.mpr (a_lt_one ht)
  field_simp
  ring

end DIOL
