import DIOL.Transition

/-!
# The OU average as a Gaussian integral

At correlation r the transition replaces x by
m + r(x − m) + sin(arccos r) v. Jensen's inequality gives a square-integrable
average. Fubini identifies it with the operator defined by duality.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Real ContinuousLinearMap
open scoped RealInnerProductSpace

namespace DIOL

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] [CompleteSpace Y]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)

omit [BorelSpace X] [CompleteSpace X] in
/-- Integrate out the direction in a square-integrable response. -/
private theorem average_memLp {ρ : Measure X} [IsFiniteMeasure ρ] {f : X × X → Y}
    (hf : MemLp f 2 (ρ.prod γ)) :
    MemLp (fun x => ∫ v, f (x, v) ∂γ) 2 ρ := by
  have hi := hf.integrable (by norm_num)
  have hs := (memLp_two_iff_integrable_sq_norm hf.aestronglyMeasurable).mp hf
  have hm := hi.integral_prod_left.aestronglyMeasurable
  rw [memLp_two_iff_integrable_sq_norm hm]
  refine hs.integral_prod_left.mono' (hm.norm.pow 2) ?_
  filter_upwards [hi.prod_right_ae, hs.prod_right_ae] with x hx hx₂
  let y := ∫ v, f (x, v) ∂γ
  have h := integral_mono ((hx.const_inner (𝕜 := ℝ) y).const_mul 2)
    ((integrable_const (‖y‖ ^ 2)).add hx₂) (fun v => by
      have hp := sq_nonneg ‖y - f (x, v)‖
      rw [norm_sub_sq_real] at hp
      change 2 * ⟪y, f (x, v)⟫ ≤ ‖y‖ ^ 2 + ‖f (x, v)‖ ^ 2
      linarith)
  simp only [Pi.add_apply] at h
  rw [integral_const_mul, integral_inner hx, integral_add
    (integrable_const _) hx₂, integral_const] at h
  simp only [Measure.real, measure_univ, ENNReal.toReal_one, one_smul] at h
  change 2 * ⟪y, y⟫ ≤ _ at h
  rw [real_inner_self_eq_norm_sq] at h
  rw [Real.norm_of_nonneg (sq_nonneg _)]
  change ‖y‖ ^ 2 ≤ _
  linarith

/-- The Mehler formula holds for every representative of an L² class. -/
theorem ou_ae {r : ℝ} (hr : r ∈ Set.Icc (-1 : ℝ) 1)
    {G : Lp Y 2 (γ.map (m + ·))} {g : X → Y} (he : G =ᵐ[γ.map (m + ·)] g) :
    ou hγ m r G =ᵐ[γ.map (m + ·)] fun x => ∫ v, g (transition m r v x) ∂γ := by
  haveI : IsProbabilityMeasure (γ.map (m + ·)) := Measure.isProbabilityMeasure_map (by fun_prop)
  have hs : MeasurePreserving (· - m) (γ.map (m + ·)) γ := by
    refine ⟨by fun_prop, ?_⟩
    rw [Measure.map_map (by fun_prop) (by fun_prop)]
    simp [Function.comp_def]
  have ht : MeasurePreserving (fun z : X × X => transition m r z.2 z.1)
      ((γ.map (m + ·)).prod γ) (γ.map (m + ·)) := by
    simpa [Function.comp_def, η, rotation_apply, transition, cos_arccos hr.1 hr.2, add_assoc]
      using (η_law hγ m (arccos r)).comp (hs.prod (MeasurePreserving.id γ))
  have hf := ((Lp.memLp G).ae_eq he).comp_measurePreserving ht
  have ha := average_memLp hf
  let H := ha.toLp _
  suffices h : ou hγ m r G = H by rw [h]; exact ha.coeFn_toLp
  apply ext_inner_left ℝ
  intro F
  have hm : MeasurePreserving (m + ·) γ (γ.map (m + ·)) := ⟨by fun_prop, rfl⟩
  rw [ou_pairing, correlation, L2.inner_def, L2.inner_def,
    integral_prod _ (L2.integrable_inner _ _),
    integral_map hm.measurable.aemeasurable (L2.integrable_inner F H).aestronglyMeasurable]
  apply integral_congr_ae
  filter_upwards [Measure.ae_ae_of_ae_prod (output_ae hγ m F 0),
    Measure.ae_ae_of_ae_prod (output_rep hγ m he (arccos r)),
    hm.quasiMeasurePreserving.ae ha.coeFn_toLp,
    hm.quasiMeasurePreserving.ae (hf.integrable (by norm_num)).prod_right_ae] with u hf hu hH hi
  rw [show H (m + u) = _ from hH, ← integral_inner hi]
  apply integral_congr_ae
  filter_upwards [hf, hu] with v h₁ h₂
  rw [h₁, h₂]
  simp [η, rotation_apply, cos_arccos hr.1 hr.2, transition, add_assoc]

end DIOL
