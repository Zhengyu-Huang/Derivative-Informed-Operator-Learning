import DIOL.Correlation
import DIOL.Gaussian

/-!
# Fourth moments and the arc bound (Appendix C.3)

A rotation through π/4 and Cauchy–Schwarz give the constant 3 directly for
Hilbert-valued Gaussian responses. The second estimate applies to curves
in a normed space, in particular to the L⁴ curve of rotated outputs.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Real Set ContinuousLinearMap
open scoped RealInnerProductSpace

namespace DIOL

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]

private theorem fourth_pair (u v : Y) :
    ‖u + v‖ ^ 4 + ‖v - u‖ ^ 4 ≤ 2 * (‖u‖ ^ 4 + ‖v‖ ^ 4) + 12 * (‖u‖ ^ 2 * ‖v‖ ^ 2) := by
  have hc := pow_le_pow_left₀ (abs_nonneg _) (abs_real_inner_le_norm u v) 2
  rw [sq_abs] at hc
  rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, pow_mul ‖v - u‖,
    norm_add_sq_real, norm_sub_sq_real, real_inner_comm u v]
  norm_num
  linarith

private theorem fourth_rotation (A : X →L[ℝ] Y) (z : X × X) :
    4 * (‖A (rotation (π / 4) z).1‖ ^ 4 + ‖A (rotation (π / 4) z).2‖ ^ 4) ≤
    2 * (‖A z.1‖ ^ 4 + ‖A z.2‖ ^ 4) + 12 * (‖A z.1‖ ^ 2 * ‖A z.2‖ ^ 2) := by
  have he : (√2 / 2) ^ 4 = 1 / 4 := by
    rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, div_pow, sq_sqrt (by norm_num)]
    norm_num
  have hs : (rotation (π / 4) z).2 = (√2 / 2) • (z.2 - z.1) := by
    simp only [rotation_apply, cos_pi_div_four, sin_pi_div_four]
    module
  rw [hs, rotation_apply, cos_pi_div_four, sin_pi_div_four, ← smul_add,
    map_smul, map_smul, map_add, map_sub, norm_smul, norm_smul, mul_pow, mul_pow,
    Real.norm_of_nonneg (by positivity : 0 ≤ √2 / 2), he]
  linarith [fourth_pair (A z.1) (A z.2)]

variable [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0)

include hγ in
/-- The conditional fourth-moment bound, with the linear map fixed. -/
theorem gaussian_fourth_moment (A : X →L[ℝ] Y) :
    (∫ v, ‖A v‖ ^ 4 ∂γ) ≤ 3 * (∫ v, ‖A v‖ ^ 2 ∂γ) ^ 2 := by
  let f := fun v => ‖A v‖ ^ 2
  let g := fun v => ‖A v‖ ^ 4
  let F := fun z : X × X => g z.1 + g z.2
  have hf : Integrable f γ :=
    ((IsGaussian.memLp_id γ (↑(2 : ℕ)) (by simp)).continuousLinearMap_comp A).integrable_norm_pow
      (by decide)
  have hg : Integrable g γ :=
    ((IsGaussian.memLp_id γ (↑(4 : ℕ)) (by simp)).continuousLinearMap_comp A).integrable_norm_pow
      (by decide)
  have h₁ : Integrable (fun z : X × X => g z.1) (γ.prod γ) :=
    measurePreserving_fst.integrable_comp_of_integrable hg
  have h₂ : Integrable (fun z : X × X => g z.2) (γ.prod γ) :=
    measurePreserving_snd.integrable_comp_of_integrable hg
  have hF : Integrable F (γ.prod γ) := h₁.add h₂
  have hi : (∫ z, F z ∂γ.prod γ) = 2 * ∫ v, g v ∂γ := by
    unfold F
    rw [integral_add h₁ h₂, integral_fun_fst, integral_fun_snd]
    simp [two_mul]
  have hr := rotation_preserving hγ (π / 4)
  have hj : (∫ z, F (rotation (π / 4) z) ∂γ.prod γ) = ∫ z, F z ∂γ.prod γ := by
    rw [← integral_map hr.measurable.aemeasurable
      (show AEStronglyMeasurable F ((γ.prod γ).map (rotation (π / 4))) by
        rw [hr.map_eq]; exact hF.aestronglyMeasurable), hr.map_eq]
  have h := integral_mono ((hr.integrable_comp_of_integrable hF).const_mul 4)
    ((hF.const_mul 2).add ((hf.mul_prod hf).const_mul 12)) (fourth_rotation A)
  simp only [Pi.add_apply, Function.comp_apply] at h
  rw [integral_const_mul, integral_add (hF.const_mul 2) ((hf.mul_prod hf).const_mul 12),
    integral_const_mul, integral_const_mul, integral_prod_mul] at h
  simp only [hj, hi] at h
  change (∫ v, g v ∂γ) ≤ 3 * (∫ v, f v ∂γ) ^ 2
  linarith

section Arc

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
  {Z D : ℝ → E} {C t : ℝ}

/-- The factor α/sin(α) is bounded by π/2 uniformly in the step size. -/
theorem arc_bound (ht : 0 < t) (hd : ∀ s, HasDerivAt Z (D s) s)
    (hb : ∀ s, ‖D s‖ ≤ C) : ‖Q Z t‖ ≤ π / 2 * C := by
  have hc := (norm_nonneg _).trans (hb 0)
  have ha : 0 ≤ α t := arcsin_nonneg.mpr (half_pos (h_pos ht)).le
  have hs := mul_le_sin ha (arcsin_le_pi_div_two _)
  rw [sin_α ht, div_mul_eq_mul_div, div_le_iff₀ pi_pos] at hs
  have hdiff := (convex_univ : Convex ℝ (univ : Set ℝ)).norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun s _ => (hd s).hasDerivWithinAt) (fun s _ => hb s) (mem_univ (-α t)) (mem_univ (α t))
  rw [Real.norm_of_nonneg (by linarith : 0 ≤ α t - -α t)] at hdiff
  rw [Q, norm_smul, norm_inv, Real.norm_of_nonneg (h_pos ht).le, inv_mul_le_iff₀ (h_pos ht)]
  linarith [mul_le_mul_of_nonneg_left hs hc]

end Arc

end DIOL
