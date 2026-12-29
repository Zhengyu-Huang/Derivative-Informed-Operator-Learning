import DIOL.LinearResponse
import Mathlib.Analysis.Calculus.ContDiff.Bounds

/-!
# Smooth cylindrical maps (Appendix A.1)

A single term depends on finitely many continuous linear coordinates.
Finite sums form the smooth class. Differentiation preserves this class
when a derivative is represented by its Gaussian response.
-/

noncomputable section

open MeasureTheory ProbabilityTheory
open scoped ContDiff RealInnerProductSpace

namespace DIOL

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
  [NormedAddCommGroup Y] [NormedSpace ℝ Y] {d : ℕ}

/-- The scalar coefficients in the smooth cylindrical class.
The bound at order zero is a bound on the coefficient itself. -/
structure SmoothCoefficient (φ : (Fin d → ℝ) → ℝ) : Prop where
  smooth : ContDiff ℝ ∞ φ
  bounded : ∀ n : ℕ, ∃ C : ℝ, ∀ z, ‖iteratedFDeriv ℝ n φ z‖ ≤ C

namespace SmoothCoefficient

variable {φ : (Fin d → ℝ) → ℝ}

theorem translate (h : SmoothCoefficient φ) (a : Fin d → ℝ) :
    SmoothCoefficient (fun z => φ (z + a)) := by
  refine ⟨h.smooth.comp (contDiff_id.add contDiff_const), ?_⟩
  intro n
  obtain ⟨C, hb⟩ := h.bounded n
  exact ⟨C, fun z => by rw [iteratedFDeriv_comp_add_right]; exact hb _⟩

theorem directional (h : SmoothCoefficient φ) (v : Fin d → ℝ) :
    SmoothCoefficient (fun z => fderiv ℝ φ z v) := by
  have hd : ContDiff ℝ ∞ (fderiv ℝ φ) := h.smooth.fderiv_right (by simp)
  refine ⟨hd.clm_apply contDiff_const, ?_⟩
  intro n
  obtain ⟨C, hb⟩ := h.bounded (n + 1)
  refine ⟨‖v‖ * C, fun z => ?_⟩
  have hn : (n : WithTop ℕ∞) ≤ ∞ := by exact_mod_cast (le_top : (n : ℕ∞) ≤ ⊤)
  apply (norm_iteratedFDeriv_clm_apply_const (hd.contDiffAt (x := z)) hn).trans
  rw [norm_iteratedFDeriv_fderiv]
  exact mul_le_mul_of_nonneg_left (hb z) (norm_nonneg _)

end SmoothCoefficient

/-- The finite sums defining the cylindrical core. For a Hilbert input
space, each coordinate of L is an inner product with a fixed vector. -/
inductive Cylindrical : (X → Y) → Prop where
  | zero : Cylindrical (fun _ => (0 : Y))
  | term {d : ℕ} {φ : (Fin d → ℝ) → ℝ} (h : SmoothCoefficient φ)
      (L : X →L[ℝ] (Fin d → ℝ)) (w : Y) : Cylindrical (fun x => φ (L x) • w)
  | add {g f : X → Y} (hg : Cylindrical g) (hf : Cylindrical f) :
      Cylindrical (fun x => g x + f x)

namespace Cylindrical

section Coordinates

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Riesz representation recovers the coordinates used in Appendix A.1. -/
theorem coordinates [CompleteSpace E] (L : E →L[ℝ] (Fin d → ℝ)) :
    ∃ u : Fin d → E, ∀ x i, L x i = ⟪x, u i⟫ := by
  let f := fun i => (ContinuousLinearMap.proj i : (Fin d → ℝ) →L[ℝ] ℝ).comp L
  refine ⟨fun i => (InnerProductSpace.toDual ℝ E).symm (f i), fun x i => ?_⟩
  rw [real_inner_comm, InnerProductSpace.toDual_symm_apply]
  rfl

theorem of_inner {φ : (Fin d → ℝ) → ℝ} (h : SmoothCoefficient φ) (u : Fin d → E) (w : Y) :
    Cylindrical (fun x => φ (fun i => ⟪x, u i⟫) • w) := by
  let L : E →L[ℝ] (Fin d → ℝ) := ContinuousLinearMap.pi (fun i => innerSL ℝ (u i))
  have he (x : E) : (fun i => ⟪x, u i⟫) = L x := by
    funext i
    exact real_inner_comm _ _
  simpa only [he] using term h L w

end Coordinates

variable {g f : X → Y}

theorem smul (hg : Cylindrical g) (c : ℝ) : Cylindrical (fun x => c • g x) := by
  induction hg with
  | zero => simpa using (zero (X := X) (Y := Y))
  | term h L w => simpa only [smul_comm c] using term h L (c • w)
  | add _ _ ih ik => simpa only [smul_add] using ih.add ik

theorem sub (hg : Cylindrical g) (hf : Cylindrical f) : Cylindrical (fun x => g x - f x) := by
  simpa only [neg_one_smul, sub_eq_add_neg] using hg.add (hf.smul (-1))

/-- Pulling back by an affine map preserves the cylindrical class. -/
theorem affine (hg : Cylindrical g) (L : X →L[ℝ] X) (c : X) :
    Cylindrical (fun x => g (L x + c)) := by
  induction hg with
  | zero => exact zero
  | term h K w =>
    simpa only [map_add, ContinuousLinearMap.comp_apply] using term (h.translate (K c)) (K.comp L) w
  | add _ _ ih ik => exact ih.add ik

theorem sum {ι : Type*} (s : Finset ι) (g : ι → X → Y) (h : ∀ i, Cylindrical (g i)) :
    Cylindrical (fun x => ∑ i ∈ s, g i x) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp only [Finset.sum_empty]; exact zero
  | @insert i s hi ih => simpa only [Finset.sum_insert hi] using (h i).add ih

theorem smooth (hg : Cylindrical g) : ContDiff ℝ ∞ g := by
  induction hg with
  | zero => exact contDiff_const
  | term h L w => exact (h.smooth.comp L.contDiff).smul contDiff_const
  | add _ _ ih ik => exact ih.add ik

private theorem term_derivative {φ : (Fin d → ℝ) → ℝ} (h : SmoothCoefficient φ)
    (L : X →L[ℝ] (Fin d → ℝ)) (w : Y) (x : X) :
    fderiv ℝ (fun y => φ (L y) • w) x = ((fderiv ℝ φ (L x)).comp L).smulRight w := by
  have hd := (h.smooth.differentiable (by simp) (L x)).hasFDerivAt
  exact ((hd.comp x L.hasFDerivAt).smul_const w).fderiv

/-- The operator and derivative bounds needed in the rotation argument. -/
theorem regular (hg : Cylindrical g) :
    (∀ x, HasFDerivAt g (fderiv ℝ g x) x) ∧ Continuous (fderiv ℝ g) ∧
    ∃ C : ℝ, (∀ x, ‖g x‖ ≤ C) ∧ ∀ x, ‖fderiv ℝ g x‖ ≤ C := by
  refine ⟨fun x => (hg.smooth.differentiable (by simp) x).hasFDerivAt,
    hg.smooth.continuous_fderiv (by simp), ?_⟩
  induction hg with
  | zero =>
    refine ⟨0, fun _ => by simp, ?_⟩
    intro x
    rw [(hasFDerivAt_const (0 : Y) x).fderiv, norm_zero]
  | term h L w =>
    obtain ⟨A, ha⟩ := h.bounded 0
    obtain ⟨B, hb⟩ := h.bounded 1
    refine ⟨max (A * ‖w‖) (B * ‖L‖ * ‖w‖), fun x => ?_, fun x => ?_⟩
    · rw [norm_smul]
      apply le_max_of_le_left
      exact mul_le_mul_of_nonneg_right (by simpa only [norm_iteratedFDeriv_zero] using ha (L x))
        (norm_nonneg _)
    · rw [term_derivative h, ContinuousLinearMap.norm_smulRight_apply]
      apply le_max_of_le_right
      apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
      apply (ContinuousLinearMap.opNorm_comp_le _ _).trans
      apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
      rw [← norm_iteratedFDeriv_zero (𝕜 := ℝ), norm_iteratedFDeriv_fderiv]
      exact hb _
  | add hg hf ih ik =>
    obtain ⟨A, ha, ha'⟩ := ih
    obtain ⟨B, hb, hb'⟩ := ik
    refine ⟨A + B, fun x => (norm_add_le _ _).trans (add_le_add (ha x) (hb x)), fun x => ?_⟩
    rw [fderiv_fun_add (hg.smooth.differentiable (by simp) x)
      (hf.smooth.differentiable (by simp) x)]
    exact (norm_add_le _ _).trans (add_le_add (ha' x) (hb' x))

/-- Expand a scalar derivative in the coordinate directions. -/
private theorem coordinate_expansion (A : (Fin d → ℝ) →L[ℝ] ℝ)
    (L : X →L[ℝ] (Fin d → ℝ)) (w : Y) :
    (A.comp L).smulRight w = ∑ i, A (Pi.single i 1) •
      (((ContinuousLinearMap.proj i : (Fin d → ℝ) →L[ℝ] ℝ).comp L).smulRight w) := by
  ext v
  have hv : (∑ i, (L v i) • (Pi.single i 1 : Fin d → ℝ)) = L v := by
    ext i
    simp [Finset.sum_apply, Pi.single_apply]
  have ha : A (L v) = ∑ i, (L v i) * A (Pi.single i 1) := by
    conv => lhs; rw [← hv, map_sum]
    simp only [map_smul, smul_eq_mul]
  simp only [ContinuousLinearMap.smulRight_apply, ContinuousLinearMap.comp_apply,
    ContinuousLinearMap.sum_apply, ContinuousLinearMap.smul_apply,
    ContinuousLinearMap.proj_apply, ha, Finset.sum_smul, smul_smul, mul_comm]

/-- Applying a fixed linear map to the derivative preserves cylindricity.
Each new coefficient is a partial derivative of an original coefficient. -/
theorem map_derivative {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (hg : Cylindrical g) (R : (X →L[ℝ] Y) →L[ℝ] V) :
    Cylindrical (R ∘ fderiv ℝ g) := by
  induction hg with
  | zero =>
    have he : (R ∘ fderiv ℝ (fun _ : X => (0 : Y))) = fun _ => 0 := by
      ext x
      rw [Function.comp_apply, (hasFDerivAt_const (0 : Y) x).fderiv, map_zero]
    rw [he]
    exact zero
  | @term d φ h L w =>
    let B := fun i : Fin d =>
      ((ContinuousLinearMap.proj i : (Fin d → ℝ) →L[ℝ] ℝ).comp L).smulRight w
    let φ' := fun (i : Fin d) (z : Fin d → ℝ) => fderiv ℝ φ z (Pi.single i 1)
    have he : R ∘ fderiv ℝ (fun x => φ (L x) • w) =
        fun x => ∑ i, φ' i (L x) • R (B i) := by
      funext x
      rw [Function.comp_apply, term_derivative h, coordinate_expansion, map_sum]
      simp only [map_smul, B, φ']
    rw [he]
    exact sum Finset.univ (fun i x => φ' i (L x) • R (B i))
      (fun i => term (h.directional _) L _)
  | @add g f hg hf ih ik =>
    have he : R ∘ fderiv ℝ (fun x => g x + f x) =
        fun x => R (fderiv ℝ g x) + R (fderiv ℝ f x) := by
      funext x
      rw [Function.comp_apply, fderiv_fun_add (hg.smooth.differentiable (by simp) x)
        (hf.smooth.differentiable (by simp) x), map_add]
    rw [he]
    exact ih.add ik

/-- A smooth cylindrical map has a smooth cylindrical derivative field in
Gaussian response coordinates. This result can be applied successively. -/
theorem field {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X] {g : X → V}
    (hg : Cylindrical g) (γ : Measure X) [IsGaussian γ] :
    Cylindrical (response γ ∘ fderiv ℝ g) := hg.map_derivative (response γ)

end Cylindrical

end DIOL
