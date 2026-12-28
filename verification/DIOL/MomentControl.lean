import DIOL.FourthBall
import DIOL.Rate

/-!
# Uniform fourth moments from smooth approximation

The bounds concern the derivative fields of the smooth approximants.
Convergence in L⁴ implies a uniform bound on their fourth moments. For the
limit argument itself, convergence of the outputs and responses in L² suffices.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology Real
open scoped ENNReal RealInnerProductSpace

namespace DIOL

variable {Y Ω : Type*} [NormedAddCommGroup Y] [MeasurableSpace Ω]
  {μ : Measure Ω} {C : ℝ}

private theorem fourth_norm {e : Ω → Y} (he : MemLp e 4 μ) :
    eLpNorm e 4 μ = ENNReal.ofReal ((∫ z, ‖e z‖ ^ 4 ∂μ) ^ (4 : ℝ)⁻¹) := by
  rw [he.eLpNorm_eq_integral_rpow_norm (by norm_num) (by norm_num)]
  norm_num

theorem FourthBound.radius {e : Ω → Y} (he : FourthBound e μ C) :
    eLpNorm e 4 μ ≤ ENNReal.ofReal (C ^ (4 : ℝ)⁻¹) := by
  rw [fourth_norm he.memLp]
  exact ENNReal.ofReal_le_ofReal (Real.rpow_le_rpow
    (integral_nonneg fun _ => by positivity) he.bound (by positivity))

theorem fourthBound_of_radius {e : Ω → Y} (he : AEStronglyMeasurable e μ) (hc : 0 ≤ C)
    (h : eLpNorm e 4 μ ≤ ENNReal.ofReal C) : FourthBound e μ (C ^ 4) := by
  have hm : MemLp e 4 μ := ⟨he, h.trans_lt ENNReal.ofReal_lt_top⟩
  have hi : 0 ≤ ∫ z, ‖e z‖ ^ 4 ∂μ := integral_nonneg fun _ => by positivity
  rw [fourth_norm hm, ENNReal.ofReal_le_ofReal_iff hc] at h
  refine ⟨hm, ?_⟩
  have hb := pow_le_pow_left₀ (Real.rpow_nonneg hi _) h 4
  have hr := Real.rpow_inv_natCast_pow hi (by decide : (4 : ℕ) ≠ 0)
  norm_num only [Nat.cast_ofNat] at hr
  rw [one_div] at hr
  rwa [hr] at hb

variable {X V : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X] [InnerProductSpace ℝ Y]
  [NormedAddCommGroup V] [InnerProductSpace ℝ V]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)
  {J : V →ₗᵢ[ℝ] Lp Y 2 γ} {G : Lp Y 2 (γ.map (m + ·))}
  {U : Lp V 2 (γ.map (m + ·))} {D : Lp Y 2 (γ.prod γ)}

include hγ in
/-- Average the Gaussian estimate over the input. -/
theorem SmoothData.fourth (p : SmoothData m J G U D)
    (hu : FourthBound U (γ.map (m + ·)) C) : FourthBound D (γ.prod γ) (3 * C) := by
  obtain ⟨_, A, K, _, hd, _, _, hb⟩ := p.operator
  have hm : MemLp D 4 (γ.prod γ) := by
    have hv := ((IsGaussian.memLp_id γ 4 (by simp)).norm.comp_measurePreserving
      (measurePreserving_snd (μ := γ) (ν := γ))).const_mul K
    apply hv.mono' (Lp.aestronglyMeasurable _)
    filter_upwards [hd] with z hz
    rw [hz]
    exact ((A _).le_opNorm _).trans (mul_le_mul_of_nonneg_right (hb _) (norm_nonneg _))
  refine ⟨hm, ?_⟩
  have hD : Integrable (fun z => ‖D z‖ ^ 4) (γ.prod γ) :=
    (show MemLp D (↑(4 : ℕ)) (γ.prod γ) by simpa using hm).integrable_norm_pow (by decide)
  have hU : Integrable (fun x => ‖U x‖ ^ 4) (γ.map (m + ·)) :=
    (show MemLp U (↑(4 : ℕ)) (γ.map (m + ·)) by simpa using hu.memLp).integrable_norm_pow
      (by decide)
  have hx : MeasurePreserving (m + ·) γ (γ.map (m + ·)) := ⟨by fun_prop, rfl⟩
  rw [integral_prod _ hD]
  apply le_trans _ (mul_le_mul_of_nonneg_left hu.bound (by norm_num : (0 : ℝ) ≤ 3))
  rw [integral_map hx.measurable.aemeasurable hU.aestronglyMeasurable, ← integral_const_mul]
  refine integral_mono_ae hD.integral_prod_left
    ((hx.integrable_comp_of_integrable hU).const_mul 3) ?_
  filter_upwards [Measure.ae_ae_of_ae_prod hd, p.represents] with x hx' hrep
  have he : (∫ v, ‖A (m + x) v‖ ^ 2 ∂γ) = ‖U (m + x)‖ ^ 2 := by
    rw [← J.norm_map (U (m + x)), ← real_inner_self_eq_norm_sq, L2.inner_def]
    apply integral_congr_ae
    filter_upwards [hx', hrep] with v h₁ h₂
    rw [real_inner_self_eq_norm_sq, ← h₂, h₁]
  have h := gaussian_fourth_moment hγ (A (m + x))
  rw [he, ← pow_mul] at h
  refine le_trans (le_of_eq (integral_congr_ae ?_)) h
  filter_upwards [hx'] with v hv
  rw [hv]

/-- Apply the mean value inequality to the L⁴ curve. Its tangent is the
pullback of the response by a measure-preserving rotation. -/
theorem SmoothData.arc (p : SmoothData m J G U D) (hD : D ∈ fourthBall (γ.prod γ) Y C)
    {t : ℝ} (ht : 0 < t) :
    Q (output hγ m G) t ∈ fourthBall (γ.prod γ) Y (π / 2 * C) := by
  haveI : Fact ((1 : ℝ≥0∞) ≤ 4) := ⟨by norm_num⟩
  obtain ⟨g, A, K, hg, hd, ha, hb, hK⟩ := p.operator
  have hg₄ : MemLp G 4 (γ.map (m + ·)) := MemLp.of_bound (Lp.aestronglyMeasurable G) K
    (by filter_upwards [hg] with x hx; rw [hx]; exact hb x)
  have hd₄ : MemLp D 4 (γ.prod γ) := ⟨Lp.aestronglyMeasurable D,
    lt_of_le_of_lt hD ENNReal.ofReal_lt_top⟩
  let Z := fun s => Lp.compMeasurePreserving _ (η_law hγ m s) (hg₄.toLp G)
  let T := fun s => Lp.compMeasurePreserving _ (rotation_preserving hγ s) (hd₄.toLp D)
  have hz (s : ℝ) : Z s =ᵐ[γ.prod γ] G ∘ η m s :=
    (Lp.coeFn_compMeasurePreserving _ (η_law hγ m s)).trans
      ((η_law hγ m s).quasiMeasurePreserving.ae hg₄.coeFn_toLp)
  have hder (s : ℝ) : HasDerivAt Z (T s) s := by
    apply rotated_derivative m (by simp) (fun u => (hz u).trans
      ((η_law hγ m u).quasiMeasurePreserving.ae hg)) s _ ha hK
    filter_upwards [Lp.coeFn_compMeasurePreserving (hd₄.toLp D) (rotation_preserving hγ s),
      (rotation_preserving hγ s).quasiMeasurePreserving.ae (hd₄.coeFn_toLp.trans hd)]
      with z he h
    exact he.trans h
  have hq : ⇑(Q Z t) =ᵐ[γ.prod γ] centeredFD G m t := by
    filter_upwards [Lp.coeFn_smul (h t)⁻¹ (Z (α t) - Z (-α t)),
      Lp.coeFn_sub (Z (α t)) (Z (-α t)), hz (α t), hz (-α t)] with z h₁ h₂ h₃ h₄
    exact h₁.trans (congrArg ((h t)⁻¹ • ·) (h₂.trans (congrArg₂ (· - ·) h₃ h₄)))
  have hu : ‖Q Z t‖ ≤ π / 2 * ‖hd₄.toLp D‖ :=
    arc_bound ht hder (fun s => (Lp.norm_compMeasurePreserving _ (rotation_preserving hγ s)).le)
  change eLpNorm ⇑(Q (output hγ m G) t) 4 (γ.prod γ) ≤ _
  rw [eLpNorm_congr_ae ((Q_output_ae hγ m G t).trans hq.symm), ← Lp.enorm_def,
    ← ofReal_norm_eq_enorm]
  apply (ENNReal.ofReal_le_ofReal hu).trans
  rw [ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_mul (by positivity),
    ofReal_norm_eq_enorm, Lp.enorm_def, eLpNorm_congr_ae hd₄.coeFn_toLp]
  exact mul_le_mul_of_nonneg_left hD bot_le

/-- The fourth-moment information used from W^{1,4} approximation. The maps
belong to L⁴ and the smooth derivative fields have uniformly bounded fourth
moments. Convergence of the approximants is only requested in L². -/
def FourthApproximation (J : V →ₗᵢ[ℝ] Lp Y 2 γ) (G : Lp Y 2 (γ.map (m + ·)))
    (U : Lp V 2 (γ.map (m + ·))) : Prop :=
  MemLp G 4 (γ.map (m + ·)) ∧
    ∃ Gₙ Uₙ C, Tendsto Gₙ atTop (𝓝 G) ∧ Tendsto Uₙ atTop (𝓝 U) ∧
      ∀ n : ℕ, (∃ d, SmoothData m J (Gₙ n) (Uₙ n) d) ∧ FourthBound (Uₙ n) (γ.map (m + ·)) C

include hγ in
/-- Uniform control of the directional derivative and all centered differences. -/
theorem FourthApproximation.control [CompleteSpace Y] (p : WeakDerivative m J G U D)
    (h : FourthApproximation m J G U) :
    ∃ C : ℝ, 0 ≤ C ∧ D ∈ fourthBall (γ.prod γ) Y C ∧
      ∀ t > 0, eLpNorm (centeredFD G m t) 4 (γ.prod γ) ≤ ENNReal.ofReal (π / 2 * C) := by
  obtain ⟨_, Gₙ, Uₙ, B, hG, hU, ha⟩ := h
  choose Dₙ hd using fun n => (ha n).1
  obtain ⟨d, hlim⟩ := directional_limit (Dₙ := Dₙ) hU fun n k =>
    (hd n).represents.distance hγ m (hd k).represents
  have he : WeakDerivative m J G U d := ⟨Gₙ, Uₙ, Dₙ, hG, hU, hlim, hd⟩
  rw [(he.unique hγ m p).1] at hlim
  let C := (3 * B) ^ (4 : ℝ)⁻¹
  have hB : 0 ≤ B := (integral_nonneg fun _ => by positivity).trans (ha 0).2.bound
  have hb (n : ℕ) : Dₙ n ∈ fourthBall (γ.prod γ) Y C :=
    ((hd n).fourth hγ m (ha n).2).radius
  refine ⟨C, by unfold C; positivity, (closed_fourthBall _ _ _).mem_of_tendsto hlim
    (Eventually.of_forall hb), ?_⟩
  intro t ht
  have hz (s : ℝ) : Tendsto (fun n => output hγ m (Gₙ n) s) atTop (𝓝 (output hγ m G s)) :=
    ((Lp.compMeasurePreservingₗᵢ ℝ _ (η_law hγ m s)).continuous.tendsto _).comp hG
  have hq : Tendsto (fun n => Q (output hγ m (Gₙ n)) t) atTop (𝓝 (Q (output hγ m G) t)) :=
    tendsto_const_nhds.smul ((hz (α t)).sub (hz (-α t)))
  rw [← eLpNorm_congr_ae (Q_output_ae hγ m G t)]
  exact (closed_fourthBall _ _ (π / 2 * C)).mem_of_tendsto hq
    (Eventually.of_forall fun n => (hd n).arc hγ m (hb n) ht)

end DIOL
