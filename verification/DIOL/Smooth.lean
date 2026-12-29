import DIOL.GaussianL2

/-!
# Differentiation along a Gaussian rotation

For a smooth operator with uniformly bounded derivative, the chain rule along
a Gaussian rotation is valid in both L² and L⁴. The dominating function is proportional to
the sum of the norms of two Gaussian draws. It has moments of every finite
order, including for infinite-dimensional inputs.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology Real Set ContinuousLinearMap
open scoped ENNReal

namespace DIOL

variable {Y : Type*} [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]

omit [InnerProductSpace ℝ Y] in
/-- Dominated convergence for representatives of curves in Lᵖ. -/
private theorem tendsto_Lp {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {p : ℝ≥0∞} [Fact (1 ≤ p)] (hp : p ≠ ⊤) {l : Filter ℝ} [l.IsCountablyGenerated]
    (F : ℝ → Lp Y p μ) (D : Lp Y p μ) (f : ℝ → Ω → Y) (d : Ω → Y)
    (hf : ∀ s, F s =ᵐ[μ] f s) (hd : D =ᵐ[μ] d)
    (b : Ω → ℝ) (hb : MemLp b p μ) (hbound : ∀ s z, ‖f s z‖ ≤ b z)
    (hlim : ∀ z, Tendsto (fun s => f s z) l (𝓝 (d z))) :
    Tendsto F l (𝓝 D) := by
  have hp₀ : p ≠ 0 := (zero_lt_one.trans_le (Fact.out : (1 : ℝ≥0∞) ≤ p)).ne'
  have hr := ENNReal.toReal_pos hp₀ hp
  let R := fun s z => ‖f s z - D z‖ ^ p.toReal
  have hdiff (s : ℝ) : MemLp (f s - ⇑D) p μ :=
    ((Lp.memLp (F s)).ae_eq (hf s)).sub (Lp.memLp D)
  have hi := tendsto_integral_filter_of_dominated_convergence (μ := μ) (l := l)
    (F := R) (f := fun _ => (0 : ℝ)) (fun z => ‖b z + ‖D z‖‖ ^ p.toReal)
    (Eventually.of_forall fun s => ((hdiff s).integrable_norm_rpow hp₀ hp).aestronglyMeasurable)
    (Eventually.of_forall fun s => ae_of_all _ fun z => by
      unfold R
      rw [Real.norm_of_nonneg (Real.rpow_nonneg (norm_nonneg _) _)]
      apply Real.rpow_le_rpow (norm_nonneg _) _ hr.le
      rw [Real.norm_eq_abs]
      exact (norm_sub_le _ _).trans ((add_le_add_right (hbound s z) _).trans (le_abs_self _)))
    ((hb.add (Lp.memLp D).norm).integrable_norm_rpow hp₀ hp) (by
      filter_upwards [hd] with z hz
      have h := ((hlim z).sub (tendsto_const_nhds (x := d z))).norm
      simpa [R, hz, Real.zero_rpow hr.ne'] using h.rpow_const (Or.inr hr.le))
  rw [integral_zero] at hi
  have ht := ENNReal.continuous_ofReal.continuousAt.tendsto.comp
    (hi.rpow_const (Or.inr (inv_pos.mpr hr).le))
  rw [Real.zero_rpow (inv_ne_zero hr.ne'), ENNReal.ofReal_zero] at ht
  apply (Lp.tendsto_Lp_iff_tendsto_eLpNorm' F D).mpr
  refine ht.congr' (Eventually.of_forall fun s => ?_)
  dsimp only
  rw [eLpNorm_congr_ae (show ⇑(F s) - ⇑D =ᵐ[μ] f s - ⇑D from
    (hf s).sub (Filter.EventuallyEq.rfl)), (hdiff s).eLpNorm_eq_integral_rpow_norm hp₀ hp]
  rfl

variable {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
  [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)
  {G : Lp Y 2 (γ.map (m + ·))} {g : X → Y}

omit [InnerProductSpace ℝ Y] in
theorem output_rep (hg : G =ᵐ[γ.map (m + ·)] g) (s : ℝ) :
    output hγ m G s =ᵐ[γ.prod γ] g ∘ η m s :=
  (output_ae hγ m G s).trans ((η_law hγ m s).quasiMeasurePreserving.ae hg)

omit [InnerProductSpace ℝ Y] in
theorem continuous_output (hg : G =ᵐ[γ.map (m + ·)] g)
    (hc : Continuous g) {C : ℝ} (hb : ∀ x, ‖g x‖ ≤ C) : Continuous (output hγ m G) := by
  apply continuous_iff_continuousAt.mpr
  intro s
  apply tendsto_Lp (by simp) _ _ (fun u => g ∘ η m u) _ (output_rep hγ m hg) (output_rep hγ m hg s)
    (fun _ => C) (memLp_const _) (fun _ _ => hb _)
  intro z
  exact (hc.tendsto _).comp (show Tendsto (fun u => η m u z) (𝓝 s) (𝓝 (η m s z)) from
    (show Continuous (fun u => η m u z) by simp only [η, rotation_apply]; fun_prop).tendsto s)

omit [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X] in
private theorem arc_deriv (z : X × X) (s : ℝ) :
    HasDerivAt (fun u => η m u z) ((rotation s z).2) s := by
  simpa only [η, rotation_apply] using ((((hasDerivAt_cos s).smul_const z.1).add
    ((hasDerivAt_sin s).smul_const z.2)).const_add m)

omit [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X] in
private theorem tangent_bound (z : X × X) (s : ℝ) :
    ‖(rotation s z).2‖ ≤ ‖z.1‖ + ‖z.2‖ := by
  rw [rotation_apply]
  apply (norm_add_le _ _).trans
  simp only [norm_smul, norm_neg, Real.norm_eq_abs]
  exact add_le_add (mul_le_of_le_one_left (norm_nonneg _) (abs_sin_le_one _))
    (mul_le_of_le_one_left (norm_nonneg _) (abs_cos_le_one _))

/-- Differentiate any representative of the rotated output in Lᵖ. -/
theorem rotated_derivative {p : ℝ≥0∞} [Fact (1 ≤ p)] (hp : p ≠ ⊤)
    {Z : ℝ → Lp Y p (γ.prod γ)} {A : X → X →L[ℝ] Y} {D : Lp Y p (γ.prod γ)}
    (hg : ∀ s, Z s =ᵐ[γ.prod γ] g ∘ η m s) (s : ℝ)
    (hd : D =ᵐ[γ.prod γ] fun z => A (η m s z) (rotation s z).2)
    (ha : ∀ x, HasFDerivAt g (A x) x) {C : ℝ} (hb : ∀ x, ‖A x‖ ≤ C) :
    HasDerivAt Z D s := by
  let f := fun (u : ℝ) (z : X × X) => u⁻¹ • (g (η m (s + u) z) - g (η m s z))
  have hder (z : X × X) (s : ℝ) : HasDerivAt (fun u => g (η m u z))
      (A (η m s z) (rotation s z).2) s :=
    (ha _).comp_hasDerivAt s (arc_deriv m z s)
  have hv := (IsGaussian.memLp_id γ p hp).norm
  have hbound : MemLp (fun z : X × X => C * (‖z.1‖ + ‖z.2‖)) p (γ.prod γ) :=
    ((hv.comp_measurePreserving measurePreserving_fst).add
      (hv.comp_measurePreserving measurePreserving_snd)).const_mul _
  rw [hasDerivAt_iff_tendsto_slope_zero]
  apply tendsto_Lp hp _ _ f _ _ hd _ hbound
  · intro u z
    have hs := (convex_univ : Convex ℝ (univ : Set ℝ)).norm_image_sub_le_of_norm_hasDerivWithin_le
      (fun u _ => (hder z u).hasDerivWithinAt)
      (fun u _ => ((A _).le_opNorm _).trans (mul_le_mul (hb _)
        (tangent_bound z u) (norm_nonneg _) ((norm_nonneg (A m)).trans (hb m))))
      (mem_univ s) (mem_univ (s + u))
    rw [add_sub_cancel_left] at hs
    by_cases h : u = 0
    · have hC := (norm_nonneg (A m)).trans (hb m)
      simp only [f, h, inv_zero, zero_smul, norm_zero]
      positivity
    unfold f
    rw [norm_smul, norm_inv, inv_mul_le_iff₀ (norm_pos_iff.mpr h),
      mul_comm]
    exact hs
  · intro z
    simpa only [f] using hasDerivAt_iff_tendsto_slope_zero.mp (hder z s)
  · intro u
    filter_upwards [Lp.coeFn_smul u⁻¹ (Z (s + u) - Z s), Lp.coeFn_sub (Z (s + u)) (Z s),
      hg (s + u), hg s] with z h₁ h₂ h₃ h₄
    simp only [f, h₁, Pi.smul_apply, h₂, Pi.sub_apply, h₃, h₄, Function.comp_apply]

/-- The mean-square tangent at angle zero is the classical directional response. -/
theorem output_derivative {A : X → X →L[ℝ] Y} {D : Lp Y 2 (γ.prod γ)}
    (hg : G =ᵐ[γ.map (m + ·)] g) (hd : D =ᵐ[γ.prod γ] fun z => A (m + z.1) z.2)
    (ha : ∀ x, HasFDerivAt g (A x) x) {C : ℝ} (hb : ∀ x, ‖A x‖ ≤ C) :
    HasDerivAt (output hγ m G) D 0 := by
  apply rotated_derivative m (by simp) (output_rep hγ m hg) 0 _ ha hb
  simpa only [η, rotation_apply, sin_zero, cos_zero, neg_zero, zero_smul, one_smul, zero_add,
    add_zero] using hd

end DIOL
