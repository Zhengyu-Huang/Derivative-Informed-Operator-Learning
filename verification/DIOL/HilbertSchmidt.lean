import DIOL.Cylindrical

/-!
# Hilbert–Schmidt coordinates of the cylindrical derivative

Fix a basis e of the direction space. A Hilbert–Schmidt operator is represented
by its square-summable family of columns in that basis. On smooth cylindrical
maps the same derivative can be represented by its Gaussian response. The
two descriptions give equal distances on every pair of approximants and hence
the same convergence criterion, in particular for p = 2 and p = 4.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

namespace DIOL

variable {X H Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
  [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  {ι κ : Type*} [Countable ι] (b : HilbertBasis ι ℝ Y) (e : HilbertBasis κ ℝ H)
  (iota : H →L[ℝ] X) (γ : Measure X) [IsGaussian γ]
  (hcov : ∀ L : X →L[ℝ] ℝ, HasSum (fun j => L (iota (e j)) ^ 2) (∫ v, L v ^ 2 ∂γ))

private def columnsLinear : (X →L[ℝ] Y) →ₗ[ℝ] lp (fun _ : κ => Y) 2 where
  toFun A := ⟨fun j => A (iota (e j)), memℓp_gen (by
    simpa using (gaussian_isometry b e iota γ hcov A).summable)⟩
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

private theorem columnsLinear_norm (A : X →L[ℝ] Y) :
    ‖columnsLinear b e iota γ hcov A‖ = ‖response γ A‖ := by
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [response_norm_sq γ b e iota hcov A]
  have h := (lp.hasSum_norm (by norm_num : (0 : ℝ) < (2 : ℝ≥0∞).toReal)
    (columnsLinear b e iota γ hcov A)).tsum_eq
  norm_num at h
  exact h.symm

/-- Columns of Aι. The scalar second moments in hcov specify ιι* as the
covariance for a centered Gaussian. -/
def hsColumns : (X →L[ℝ] Y) →L[ℝ] lp (fun _ : κ => Y) 2 :=
  (columnsLinear b e iota γ hcov).mkContinuous ‖response (Y := Y) γ‖ fun A =>
    (columnsLinear_norm b e iota γ hcov A).trans_le ((response γ).le_opNorm A)

theorem hsColumns_apply (A : X →L[ℝ] Y) (j : κ) :
    hsColumns b e iota γ hcov A j = A (iota (e j)) := rfl

/-- The Hilbert–Schmidt norm of the restriction equals the L² norm of the response. -/
theorem hsColumns_norm (A : X →L[ℝ] Y) :
    ‖hsColumns b e iota γ hcov A‖ = ‖response γ A‖ :=
  columnsLinear_norm b e iota γ hcov A

theorem hsColumns_distance (A B : X →L[ℝ] Y) :
    dist (hsColumns b e iota γ hcov A) (hsColumns b e iota γ hcov B) =
      dist (response γ A) (response γ B) := by
  rw [dist_eq_norm, dist_eq_norm, ← map_sub, ← map_sub, hsColumns_norm]

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (p : ℝ≥0∞)

/-- The derivative discrepancy measured in either system of coordinates.
There is no restriction on the distribution of x. -/
theorem hsColumns_eLpNorm (A B : Ω → X →L[ℝ] Y) :
    eLpNorm (hsColumns b e iota γ hcov ∘ A - hsColumns b e iota γ hcov ∘ B) p μ =
      eLpNorm (response γ ∘ A - response γ ∘ B) p μ := by
  apply eLpNorm_congr_norm_ae
  exact ae_of_all _ fun x => by
    simpa only [dist_eq_norm] using hsColumns_distance b e iota γ hcov (A x) (B x)

variable [Fact (1 ≤ p)]

private theorem cauchy_of_dist_eq {E F : Type*} [NormedAddCommGroup E] [NormedAddCommGroup F]
    {f : ℕ → Ω → E} {g : ℕ → Ω → F} (hf : ∀ n, MemLp (f n) p μ) (hg : ∀ n, MemLp (g n) p μ)
    (he : ∀ m n, eLpNorm (f m - f n) p μ = eLpNorm (g m - g n) p μ) :
    CauchySeq (fun n => (hf n).toLp (f n)) ↔ CauchySeq (fun n => (hg n).toLp (g n)) := by
  have hd (m n : ℕ) : dist ((hf m).toLp (f m)) ((hf n).toLp (f n)) =
      dist ((hg m).toLp (g m)) ((hg n).toLp (g n)) := by
    rw [dist_eq_norm, dist_eq_norm, ← MemLp.toLp_sub, ← MemLp.toLp_sub,
      Lp.norm_toLp, Lp.norm_toLp, he]
  simp only [Metric.cauchySeq_iff, hd]

private theorem cauchy_iff_exists_limit {E : Type*} [NormedAddCommGroup E] [CompleteSpace E]
    {f : ℕ → Ω → E} (hf : ∀ n, MemLp (f n) p μ) :
    CauchySeq (fun n => (hf n).toLp (f n)) ↔
      ∃ U : Lp E p μ, Tendsto (fun n => eLpNorm (f n - ⇑U) p μ) atTop (𝓝 0) := by
  have he (U : Lp E p μ) : Tendsto (fun n => (hf n).toLp (f n)) atTop (𝓝 U) ↔
      Tendsto (fun n => eLpNorm (f n - ⇑U) p μ) atTop (𝓝 0) := by
    simpa only [Lp.toLp_coeFn] using
      (Lp.tendsto_Lp_iff_tendsto_eLpNorm'' f hf U (Lp.memLp U) (fi := atTop))
  constructor
  · intro hc
    obtain ⟨U, hU⟩ := cauchySeq_tendsto_of_complete hc
    exact ⟨U, (he U).mp hU⟩
  · rintro ⟨U, hU⟩
    exact ((he U).mpr hU).cauchySeq

omit [CompleteSpace X] [Fact (1 ≤ p)] in
theorem Cylindrical.memLp_derivative {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (ρ : Measure X) [IsFiniteMeasure ρ] {g : X → Y} (hg : Cylindrical g)
    (R : (X →L[ℝ] Y) →L[ℝ] V) : MemLp (R ∘ fderiv ℝ g) p ρ := by
  obtain ⟨_, hc, C, _, hb⟩ := hg.regular
  apply MemLp.of_bound (R.continuous.comp hc).aestronglyMeasurable (‖R‖ * C)
  exact ae_of_all _ fun x => (R.le_opNorm _).trans
    (mul_le_mul_of_nonneg_left (hb x) (norm_nonneg _))

/-- Equivalent derivative limits for a given sequence from the cylindrical
core. The operator part of the Sobolev norm is unchanged. -/
theorem cylindrical_limits_iff [CompleteSpace Y] (ρ : Measure X) [IsFiniteMeasure ρ]
    {g : ℕ → X → Y} (hg : ∀ n, Cylindrical (g n)) :
    (∃ B : Lp (lp (fun _ : κ => Y) 2) p ρ,
      Tendsto (fun n => eLpNorm (hsColumns b e iota γ hcov ∘ fderiv ℝ (g n) - ⇑B) p ρ)
        atTop (𝓝 0)) ↔
    (∃ U : Lp (Lp Y 2 γ) p ρ,
      Tendsto (fun n => eLpNorm (response γ ∘ fderiv ℝ (g n) - ⇑U) p ρ) atTop (𝓝 0)) := by
  have hB := fun n => (hg n).memLp_derivative p ρ (hsColumns b e iota γ hcov)
  have hU := fun n => (hg n).memLp_derivative p ρ (response γ)
  rw [← cauchy_iff_exists_limit ρ p hB, ← cauchy_iff_exists_limit ρ p hU]
  exact cauchy_of_dist_eq ρ p _ _ fun m n =>
    hsColumns_eLpNorm b e iota γ hcov ρ p (fderiv ℝ (g m)) (fderiv ℝ (g n))

variable (ρ : Measure X) [IsFiniteMeasure ρ] {g : ℕ → X → Y}
  {B : Lp (lp (fun _ : κ => Y) 2) p ρ} {U : Lp (Lp Y 2 γ) p ρ}

/-- The limit fields have equal distances to corresponding classical
derivatives, on a common set of full measure. In particular A = 0 gives
equality of their pointwise norms. -/
theorem cylindrical_limits_distance (hg : ∀ n, Cylindrical (g n))
    (hB : Tendsto (fun n => eLpNorm (hsColumns b e iota γ hcov ∘ fderiv ℝ (g n) - ⇑B) p ρ)
      atTop (𝓝 0))
    (hU : Tendsto (fun n => eLpNorm (response γ ∘ fderiv ℝ (g n) - ⇑U) p ρ) atTop (𝓝 0)) :
    ∀ᵐ x ∂ρ, ∀ A : X →L[ℝ] Y,
      dist (B x) (hsColumns b e iota γ hcov A) = dist (U x) (response γ A) := by
  have hp : p ≠ 0 := (zero_lt_one.trans_le (Fact.out : 1 ≤ p)).ne'
  obtain ⟨i, hi, h₁⟩ := (tendstoInMeasure_of_tendsto_eLpNorm hp
    (fun n => ((hg n).memLp_derivative p ρ (hsColumns b e iota γ hcov)).aestronglyMeasurable)
    (Lp.aestronglyMeasurable B) hB).exists_seq_tendsto_ae
  obtain ⟨k, hk, h₂⟩ := (tendstoInMeasure_of_tendsto_eLpNorm hp
    (fun n => ((hg (i n)).memLp_derivative p ρ (response γ)).aestronglyMeasurable)
    (Lp.aestronglyMeasurable U) (hU.comp hi.tendsto_atTop)).exists_seq_tendsto_ae
  filter_upwards [h₁, h₂] with x hx hy
  intro A
  apply tendsto_nhds_unique ((hx.comp hk.tendsto_atTop).dist (tendsto_const_nhds
    (x := hsColumns b e iota γ hcov A)))
  exact (hy.dist (tendsto_const_nhds (x := response γ A))).congr
    fun n => (hsColumns_distance b e iota γ hcov (fderiv ℝ (g (i (k n))) x) A).symm

/-- The restriction condition in Assumption A.1 in column and response
coordinates. A may be chosen to be the classical derivative of a representative. -/
theorem cylindrical_limits_compatible (hg : ∀ n, Cylindrical (g n))
    (hB : Tendsto (fun n => eLpNorm (hsColumns b e iota γ hcov ∘ fderiv ℝ (g n) - ⇑B) p ρ)
      atTop (𝓝 0))
    (hU : Tendsto (fun n => eLpNorm (response γ ∘ fderiv ℝ (g n) - ⇑U) p ρ) atTop (𝓝 0))
    (A : X → X →L[ℝ] Y) :
    (B =ᵐ[ρ] hsColumns b e iota γ hcov ∘ A) ↔ (U =ᵐ[ρ] response γ ∘ A) := by
  have hd := cylindrical_limits_distance b e iota γ hcov p ρ hg hB hU
  constructor
  · intro hb
    filter_upwards [hd, hb] with x hx he
    exact dist_eq_zero.mp ((hx (A x)).symm.trans (dist_eq_zero.mpr he))
  · intro hu
    filter_upwards [hd, hu] with x hx he
    exact dist_eq_zero.mp ((hx (A x)).trans (dist_eq_zero.mpr he))

end DIOL
