import DIOL.Compatibility
import DIOL.Smoothing
import Mathlib.MeasureTheory.Function.AEEqOfIntegral
import Mathlib.MeasureTheory.Measure.SeparableMeasure

/-!
# Best linear response in the direction variable

Testing the mixed term against indicators of input sets times a linear
response gives orthogonality at almost every input. A countable dense
family of responses yields a single exceptional set for all competitors.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology Real Set
open scoped ENNReal RealInnerProductSpace

namespace DIOL

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)
  {G : Lp Y 2 (γ.map (m + ·))} {U T : Lp (Lp Y 2 γ) 2 (γ.map (m + ·))}
  {S : Lp Y 2 (γ.prod γ)}

/-- The closed subspace of L²(γ) spanned by bounded linear responses. -/
def linearResponses (γ : Measure X) [IsGaussian γ] (Y : Type*) [NormedAddCommGroup Y]
    [InnerProductSpace ℝ Y] : Submodule ℝ (Lp Y 2 γ) :=
  (LinearMap.range (response (Y := Y) γ)).topologicalClosure

/-- Almost every derivative field value belongs to the closed space of linear responses. -/
theorem HasGradient.linear_ae (p : HasGradient m G U) :
    ∀ᵐ x ∂γ.map (m + ·), U x ∈ linearResponses γ Y := by
  obtain ⟨_, Uₙ, _, hu, hn⟩ := (hasGradient_iff m).mp p
  obtain ⟨k, _, hk⟩ := (tendstoInMeasure_of_tendsto_Lp hu).exists_seq_tendsto_ae
  have h (n : ℕ) : ∀ᵐ x ∂γ.map (m + ·), Uₙ n x ∈ LinearMap.range (response (Y := Y) γ) := by
    obtain ⟨g, _, _, he⟩ := hn n
    filter_upwards [he] with x hx
    exact ⟨fderiv ℝ g x, hx.symm⟩
  filter_upwards [hk, ae_all_iff.mpr h] with x hx hall
  exact mem_closure_iff_seq_limit.mpr ⟨_, fun i => hall (k i), hx⟩

variable [CompleteSpace Y]

/-- The residual pairs to zero with every square-integrable linear test.
The field of test operators A need not be the derivative of an operator. -/
theorem HasGradient.orthogonal (p : HasGradient m G U) {t : ℝ} (ht : 0 < t)
    (A : X → X →L[ℝ] Y) (hS : S =ᵐ[γ.prod γ] fun z => A (m + z.1) z.2)
    (hT : Represents m LinearIsometry.id T S) :
    ⟪S, Q (output hγ m G) t - (p.averaged hγ m ht).direction hγ m⟫ = 0 := by
  have htest (s : ℝ) : ⟪S, output hγ m G s⟫ = sin s * correlation hγ m T U (cos s) := by
    obtain ⟨Gₙ, Uₙ, _, hg, hu, _, hn⟩ := p.spec hγ m
    have hz : Tendsto (fun n => output hγ m (Gₙ n) s) atTop (𝓝 (output hγ m G s)) :=
      ((Lp.compMeasurePreservingₗᵢ ℝ _ (η_law hγ m s)).continuous.tendsto _).comp hg
    have hc := (correlation_uniform hγ m (tendsto_const_nhds (x := T)) hu).tendsto_at (cos s)
    refine tendsto_nhds_unique ((tendsto_const_nhds (x := S)).inner hz)
      (((tendsto_const_nhds (x := sin s)).mul hc).congr' (Eventually.of_forall fun n => ?_))
    dsimp only
    rw [gaussian_linear_test hγ m A hS ((hn n).derivative hγ m), hT.inner hγ m (hn n).represents]
  rw [inner_sub_right, mixed_of_test ht htest,
    hT.pairing hγ m ((p.averaged hγ m ht).spec hγ m).represents, ou_pairing, sub_self]

/-- Localize the mixed test to an arbitrary measurable set of centered inputs. -/
private theorem HasGradient.localized (p : HasGradient m G U) {t : ℝ} (ht : 0 < t)
    (A : X →L[ℝ] Y) (E : Set X) (he : MeasurableSet E) :
    let R := Q (output hγ m G) t - (p.averaged hγ m ht).direction hγ m
    (∫ x in E, ∫ v, ⟪A v, R (x, v)⟫ ∂γ ∂γ) = 0 := by
  classical
  let R := Q (output hγ m G) t - (p.averaged hγ m ht).direction hγ m
  let B := fun x => if x - m ∈ E then A else 0
  let s := fun z : X × X => B (m + z.1) z.2
  let b := response γ ∘ B
  have hs : MemLp s 2 (γ.prod γ) := by
    have hm := (IsGaussian.memLp_id γ 2 (by simp)).continuousLinearMap_comp A
    have hv := hm.comp_measurePreserving (measurePreserving_snd (μ := γ))
    apply (hv.indicator (he.preimage measurable_fst)).ae_eq
    filter_upwards with z
    simp [indicator_apply, s, B, apply_ite (fun L : X →L[ℝ] Y => L z.2), add_sub_cancel_left]
  have hb : MemLp b 2 (γ.map (m + ·)) := by
    apply ((memLp_const (response γ A)).indicator
      (he.preimage (show Measurable (· - m) by fun_prop))).ae_eq
    filter_upwards with x
    simp [indicator_apply, b, B, apply_ite (response γ)]
  let S := hs.toLp s
  let T := hb.toLp b
  have hrep : Represents m LinearIsometry.id T S := by
    have hx : MeasurePreserving (m + ·) γ (γ.map (m + ·)) := ⟨by fun_prop, rfl⟩
    filter_upwards [Measure.ae_ae_of_ae_prod hs.coeFn_toLp,
      hx.quasiMeasurePreserving.ae hb.coeFn_toLp] with x h₁ h₂
    change (fun v => S (x, v)) =ᵐ[γ] T (m + x)
    rw [show T (m + x) = b (m + x) from h₂]
    filter_upwards [h₁, response_ae γ (B (m + x))] with v hv hw
    exact hv.trans hw.symm
  have hz : ⟪S, R⟫ = 0 := p.orthogonal hγ m ht B hs.coeFn_toLp hrep
  dsimp only
  rw [← integral_indicator he, ← hz, L2.inner_def, integral_prod _ (L2.integrable_inner _ _)]
  apply integral_congr_ae
  filter_upwards [Measure.ae_ae_of_ae_prod hs.coeFn_toLp] with x hx
  by_cases h : x ∈ E
  · rw [indicator_of_mem h]
    apply integral_congr_ae
    filter_upwards [hx] with v hv
    rw [hv]
    simp [s, B, h, add_sub_cancel_left, R]
  · rw [indicator_of_notMem h, ← integral_zero X ℝ]
    apply integral_congr_ae
    filter_upwards [hx] with v hv
    rw [hv]
    simp [s, B, h, add_sub_cancel_left]

private theorem HasGradient.direction_inner_ae (p : HasGradient m G U) {t : ℝ} (ht : 0 < t)
    (A : X →L[ℝ] Y) :
    let R := Q (output hγ m G) t - (p.averaged hγ m ht).direction hγ m
    ∀ᵐ x ∂γ, (∫ v, ⟪A v, R (x, v)⟫ ∂γ) = 0 := by
  let R := Q (output hγ m G) t - (p.averaged hγ m ht).direction hγ m
  have ha : MemLp (fun z : X × X => A z.2) 2 (γ.prod γ) :=
    ((IsGaussian.memLp_id γ 2 (by simp)).continuousLinearMap_comp A).comp_measurePreserving
      measurePreserving_snd
  have hi : Integrable (fun z : X × X => ⟪A z.2, R z⟫) (γ.prod γ) := by
    apply (L2.integrable_inner (𝕜 := ℝ) (ha.toLp _) R).congr
    filter_upwards [ha.coeFn_toLp] with z hz
    rw [hz]
  exact hi.integral_prod_left.ae_eq_zero_of_forall_setIntegral_eq_zero
    (fun E he _ => p.localized hγ m ht A E he)

variable [SecondCountableTopology Y]

omit [CompleteSpace Y] in
/-- Pass from each fixed linear test to all tests outside a common null set. -/
private theorem fiber_orthogonal (R : Lp Y 2 (γ.prod γ))
    (h : ∀ A : X →L[ℝ] Y, ∀ᵐ x ∂γ, (∫ v, ⟪A v, R (x, v)⟫ ∂γ) = 0) :
    ∀ᵐ x ∂γ, ∃ W : Lp Y 2 γ, W =ᵐ[γ] (fun v => R (x, v)) ∧
      ∀ L ∈ linearResponses γ Y, ⟪L, W⟫ = 0 := by
  haveI : Fact ((2 : ℝ≥0∞) ≠ ⊤) := ⟨by simp⟩
  haveI : SecondCountableTopology (Lp Y 2 γ) := inferInstance
  let V := LinearMap.range (response (Y := Y) γ)
  haveI : SecondCountableTopology V :=
    TopologicalSpace.Subtype.secondCountableTopology (V : Set (Lp Y 2 γ))
  let e := TopologicalSpace.denseSeq V
  have he : DenseRange e := TopologicalSpace.denseRange_denseSeq V
  choose A hA using fun n => (show ∃ A, response γ A = (e n).val from (e n).property)
  have hi := ((Lp.memLp R).norm.integrable_sq).prod_right_ae
  filter_upwards [hi, ae_all_iff.mpr (fun n => h (A n))] with x hx hz
  have hm : MemLp (fun v => R (x, v)) 2 γ := by
    apply (memLp_two_iff_integrable_sq_norm _).mpr hx
    exact ((Lp.stronglyMeasurable R).comp_measurable
      (show Measurable (fun v : X => (x, v)) by fun_prop)).aestronglyMeasurable
  let W := hm.toLp _
  refine ⟨W, hm.coeFn_toLp, ?_⟩
  have htest (n : ℕ) : ⟪(e n).val, W⟫ = 0 := by
    rw [← hA n, L2.inner_def, ← hz n]
    apply integral_congr_ae
    filter_upwards [hm.coeFn_toLp, response_ae γ (A n)] with v hv hv'
    exact congrArg₂ (fun u w : Y => ⟪u, w⟫) hv' hv
  have hv (v : V) : ⟪v.val, W⟫ = 0 :=
    he.induction_on (p := fun u => ⟪u.val, W⟫ = 0) v
      (isClosed_eq (continuous_subtype_val.inner continuous_const) continuous_const) htest
  have hc : closure (V : Set (Lp Y 2 γ)) ⊆ {L | ⟪L, W⟫ = 0} :=
    closure_minimal (fun L hL => hv ⟨L, hL⟩)
      (isClosed_eq (continuous_id.inner continuous_const) continuous_const)
  exact fun _ hL => hc hL

/-- For almost every input x, the smoothed derivative is the unique best
linear response in v to the centered finite difference. The Pythagorean
identity gives the excess squared error for every competing response. -/
theorem HasGradient.best_response (p : HasGradient m G U) {t : ℝ} (ht : 0 < t) :
    ∀ᵐ x ∂γ.map (m + ·),
      let A := ou hγ m (q t) U x
      A ∈ linearResponses γ Y ∧
      ∃ Z : Lp Y 2 γ, Z =ᵐ[γ] (fun v => centeredFD G m t (x - m, v)) ∧
        ∀ L ∈ linearResponses γ Y, ‖Z - L‖ ^ 2 = ‖Z - A‖ ^ 2 + ‖A - L‖ ^ 2 := by
  let a := p.averaged hγ m ht
  let F := Q (output hγ m G) t
  let D := a.direction hγ m
  let R := F - D
  have hr := fiber_orthogonal R (fun A => p.direction_inner_ae hγ m ht A)
  have hs : MeasurePreserving (· - m) (γ.map (m + ·)) γ := by
    refine ⟨by fun_prop, ?_⟩
    rw [Measure.map_map (by fun_prop) (by fun_prop)]
    simp [Function.comp_def]
  have hrep := (a.spec hγ m).represents
  have hdiff := Measure.ae_ae_of_ae_prod (Lp.coeFn_sub F D)
  have he := Measure.ae_ae_of_ae_prod (Q_output_ae hγ m G t)
  filter_upwards [a.linear_ae m, hs.quasiMeasurePreserving.ae hr, hs.quasiMeasurePreserving.ae hrep,
    hs.quasiMeasurePreserving.ae hdiff, hs.quasiMeasurePreserving.ae he] with x hx hw hd hsub hq
  obtain ⟨W, hW, horth⟩ := hw
  let A := ou hγ m (q t) U x
  refine ⟨hx, W + A, ?_, ?_⟩
  · rw [add_sub_cancel] at hd
    filter_upwards [Lp.coeFn_add W A, hW, hd, hsub, hq] with v h₁ h₂ h₃ h₄ h₅
    change D (x - m, v) = A v at h₃
    change R (x - m, v) = F (x - m, v) - D (x - m, v) at h₄
    change W v = R (x - m, v) at h₂
    rw [h₁, Pi.add_apply, h₂, h₄, h₃, sub_add_cancel]
    exact h₅
  · intro L hL
    change ‖W + A - L‖ ^ 2 = ‖W + A - A‖ ^ 2 + ‖A - L‖ ^ 2
    rw [add_sub_cancel_right, add_sub_assoc, norm_add_sq_real, real_inner_comm,
      horth _ ((linearResponses γ Y).sub_mem hx hL), mul_zero, add_zero]

end DIOL
