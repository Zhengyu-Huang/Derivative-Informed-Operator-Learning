import DIOL.ColumnOperator
import DIOL.Consistency
import DIOL.HilbertSchmidt

/-!
# Gaussian representation for a general input law (Lemma A.2)

The input law ρ is any finite measure. The independent direction has Gaussian
law γ, with the scalar second moments specified by hcov. The pointwise
isometry extends to the joint space by Fubini. Applied to differences, it
gives convergence and independence of the approximating sequence once the
weak derivative is unique at G.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology

namespace DIOL

variable {X H Y ι κ : Type*}
  [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  {ρ : Measure X} [IsFiniteMeasure ρ]
  {γ : Measure X} [IsGaussian γ] [Countable ι]
  (b : HilbertBasis ι ℝ Y) (e : HilbertBasis κ ℝ H) (iota : H →L[ℝ] X)
  (hcov : ∀ L : X →L[ℝ] ℝ, HasSum (fun j => L (iota (e j)) ^ 2) (∫ v, L v ^ 2 ∂γ))
  {B C : Lp (lp (fun _ : κ => Y) 2) 2 ρ}
  {D E : Lp Y 2 (ρ.prod γ)}
  {A P : X → X →L[ℝ] Y}

local notation "cols" => hsColumns b e iota γ hcov

variable {G : Lp Y 2 ρ}

/-- A cylindrical sequence converges in mean square to G, and the columns
of its derivatives along iota converge in mean square to B (Section 2.2). -/
def ColumnApproximation (g : ℕ → X → Y) (G : Lp Y 2 ρ)
    (B : Lp (lp (fun _ : κ => Y) 2) 2 ρ) : Prop :=
  (∀ n, Cylindrical (g n)) ∧
  Tendsto (fun n => eLpNorm (g n - ⇑G) 2 ρ) atTop (𝓝 0) ∧
  Tendsto (fun n => eLpNorm (cols ∘ fderiv ℝ (g n) - ⇑B) 2 ρ) atTop (𝓝 0)

omit [IsFiniteMeasure ρ] in
/-- The restriction identity in Assumption A.1 is equivalent to equality
of the corresponding columns, for any input law. -/
theorem columnOperator_ae_iff [CompleteSpace Y] :
    (∀ᵐ x ∂ρ, columnOperator e (B x) = (A x).comp iota) ↔ B =ᵐ[ρ] cols ∘ A := by
  constructor
  · intro ha
    filter_upwards [ha] with x hx
    ext j
    exact (columnOperator_apply_basis e (B x) j).symm.trans (DFunLike.congr_fun hx (e j))
  · intro hb
    filter_upwards [hb] with x hx
    rw [hx]
    exact (columnOperator_unique e _ (fun _ => rfl)).symm

private theorem fiber_norm_sq (L : X →L[ℝ] Y) :
    ‖cols L‖ ^ 2 = ∫ v, ‖L v‖ ^ 2 ∂γ := by
  rw [hsColumns_norm, response_norm_sq γ b e iota hcov,
    (gaussian_isometry b e iota γ hcov L).tsum_eq]

omit [IsFiniteMeasure ρ] in
/-- Integrability is derived even when the operator norms of A are unbounded. -/
private theorem joint_response (hB : B =ᵐ[ρ] cols ∘ A)
    (hm : AEStronglyMeasurable (fun z : X × X => A z.1 z.2) (ρ.prod γ)) :
    ∃ D : Lp Y 2 (ρ.prod γ), D =ᵐ[ρ.prod γ] fun z => A z.1 z.2 := by
  have hmem : MemLp (fun z : X × X => A z.1 z.2) 2 (ρ.prod γ) := by
    rw [memLp_two_iff_integrable_sq_norm hm]
    apply (integrable_prod_iff (f := fun z : X × X => ‖A z.1 z.2‖ ^ 2) (hm.norm.pow 2)).mpr
    constructor
    · exact ae_of_all _ fun x =>
        ((IsGaussian.memLp_id γ 2 (by simp)).continuousLinearMap_comp (A x)).norm.integrable_sq
    · apply (Lp.memLp B).norm.integrable_sq.congr
      filter_upwards [hB] with x hx
      simp only [hx, Function.comp_apply, Real.norm_eq_abs, abs_pow, abs_norm]
      exact fiber_norm_sq b e iota hcov (A x)
  exact ⟨hmem.toLp _, hmem.coeFn_toLp⟩

private theorem field_isometry (hB : B =ᵐ[ρ] cols ∘ A)
    (hD : D =ᵐ[ρ.prod γ] fun z => A z.1 z.2) : ‖D‖ = ‖B‖ := by
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  obtain ⟨hi, he⟩ := sample_sq_error (MeasurePreserving.id _) D hD
  rw [← he, integral_prod _ hi,
    ← (sample_sq_error (MeasurePreserving.id _) B hB).2]
  exact integral_congr_ae (ae_of_all _ fun x => (fiber_norm_sq b e iota hcov (A x)).symm)

private theorem field_distance (hB : B =ᵐ[ρ] cols ∘ A)
    (hD : D =ᵐ[ρ.prod γ] fun z => A z.1 z.2)
    (hC : C =ᵐ[ρ] cols ∘ P)
    (hE : E =ᵐ[ρ.prod γ] fun z => P z.1 z.2) : ‖D - E‖ = ‖B - C‖ := by
  apply field_isometry b e iota hcov (A := fun x => A x - P x)
  · filter_upwards [Lp.coeFn_sub B C, hB, hC] with x hx hy hz
    rw [hx, Pi.sub_apply, hy, hz, Function.comp_apply, Function.comp_apply,
      Function.comp_apply, map_sub]
  · exact (Lp.coeFn_sub D E).trans (hD.sub hE)

private theorem lift_sequence {g : ℕ → X → Y}
    (hg : ColumnApproximation b e iota hcov g G B) :
    ∃ (Bₙ : ℕ → Lp (lp (fun _ : κ => Y) 2) 2 ρ) (Dₙ : ℕ → Lp Y 2 (ρ.prod γ)),
      Tendsto Bₙ atTop (𝓝 B) ∧
      (∀ n, Bₙ n =ᵐ[ρ] cols ∘ fderiv ℝ (g n)) ∧
      (∀ n, Dₙ n =ᵐ[ρ.prod γ] fun z => fderiv ℝ (g n) z.1 z.2) := by
  have hb := fun n => (hg.1 n).memLp_derivative 2 ρ cols
  let Bₙ := fun n => (hb n).toLp _
  have hc (n : ℕ) : Bₙ n =ᵐ[ρ] cols ∘ fderiv ℝ (g n) := (hb n).coeFn_toLp
  have ht : Tendsto Bₙ atTop (𝓝 B) := by
    rw [Lp.tendsto_Lp_iff_tendsto_eLpNorm']
    exact hg.2.2.congr fun n => eLpNorm_congr_ae ((hc n).symm.sub EventuallyEq.rfl)
  have hd (n : ℕ) := joint_response b e iota hcov (hc n)
    (((hg.1 n).regular.2.1.comp continuous_fst).clm_apply continuous_snd).aestronglyMeasurable
  choose Dₙ hd' using hd
  exact ⟨Bₙ, Dₙ, ht, hc, hd'⟩

variable [CompleteSpace Y]

/-- Construct the common limit in L² and identify it for any jointly
measurable operator action whose restriction agrees with the weak derivative. -/
theorem ColumnApproximation.exists_response
    (approx : ∃ g, ColumnApproximation b e iota hcov g G B)
    (closedAt : ∀ g C, ColumnApproximation b e iota hcov g G C → C = B) :
    ∃ D : Lp Y 2 (ρ.prod γ), ‖D‖ ^ 2 = ‖B‖ ^ 2 ∧
      (∀ g C, ColumnApproximation b e iota hcov g G C →
        ∃ Dₙ : ℕ → Lp Y 2 (ρ.prod γ),
          (∀ n, Dₙ n =ᵐ[ρ.prod γ] fun z => fderiv ℝ (g n) z.1 z.2) ∧
          Tendsto Dₙ atTop (𝓝 D)) ∧
      (∀ A : X → X →L[ℝ] Y,
        (∀ᵐ x ∂ρ, columnOperator e (B x) = (A x).comp iota) →
        AEStronglyMeasurable (fun z : X × X => A z.1 z.2) (ρ.prod γ) →
        D =ᵐ[ρ.prod γ] fun z => A z.1 z.2) := by
  obtain ⟨g, hg⟩ := approx
  obtain ⟨Bₙ, Dₙ, ht, hb, hd⟩ := lift_sequence b e iota hcov hg
  obtain ⟨D, hD⟩ := directional_limit (Dₙ := Dₙ) ht fun i j =>
    field_distance b e iota hcov (hb i) (hd i) (hb j) (hd j)
  refine ⟨D, ?_, ?_, ?_⟩
  · have he : ‖D‖ = ‖B‖ := tendsto_nhds_unique hD.norm
      (ht.norm.congr fun n => (field_isometry b e iota hcov (hb n) (hd n)).symm)
    rw [he]
  · intro f C hf
    obtain rfl := closedAt f C hf
    obtain ⟨Cₙ, Eₙ, hs, hc, he⟩ := lift_sequence b e iota hcov hf
    obtain ⟨E, hE⟩ := directional_limit (Dₙ := Eₙ) hs fun i j =>
      field_distance b e iota hcov (hc i) (he i) (hc j) (he j)
    have eq : E = D := directional_unique hs ht hE hD fun n =>
      field_distance b e iota hcov (hc n) (he n) (hb n) (hd n)
    exact ⟨Eₙ, he, eq ▸ hE⟩
  · intro A ha hm
    have hB := (columnOperator_ae_iff b e iota hcov (B := B) (A := A)).mp ha
    obtain ⟨E, he⟩ := joint_response b e iota hcov hB hm
    have eq : D = E := directional_unique ht (tendsto_const_nhds (x := B)) hD
      (tendsto_const_nhds (x := E)) fun n => field_distance b e iota hcov (hb n) (hd n) hB he
    exact eq.symm ▸ he

/-- Lemma A.2. For a fixed G, `closedAt` is the uniqueness of the derivative
limit assumed in Section 2.2. Every approximating sequence gives the same D,
whose second moment is the squared Hilbert–Schmidt derivative norm. The
restriction and joint measurability in Assumption A.1 identify D with the
classical derivative applied to the Gaussian direction. -/
theorem gaussian_representation [MeasurableSpace Y] [BorelSpace Y] [SecondCountableTopology Y]
    (approx : ∃ g, ColumnApproximation b e iota hcov g G B)
    (closedAt : ∀ g C, ColumnApproximation b e iota hcov g G C → C = B) :
    ∃ D : Lp Y 2 (ρ.prod γ), (∫ z, ‖D z‖ ^ 2 ∂ρ.prod γ) = ‖B‖ ^ 2 ∧
      (∀ g C, ColumnApproximation b e iota hcov g G C →
        Tendsto (fun n => eLpNorm ((fun z : X × X => fderiv ℝ (g n) z.1 z.2) - ⇑D)
          2 (ρ.prod γ)) atTop (𝓝 0)) ∧
      (∀ f : X → Y,
        (∀ᵐ x ∂ρ, columnOperator e (B x) = (fderiv ℝ f x).comp iota) →
        Measurable (fun z : X × X => fderiv ℝ f z.1 z.2) →
        D =ᵐ[ρ.prod γ] fun z => fderiv ℝ f z.1 z.2) := by
  obtain ⟨D, hd, hu, hc⟩ :=
    ColumnApproximation.exists_response b e iota hcov approx closedAt
  refine ⟨D, ?_, ?_, fun f hr hm => hc (fderiv ℝ f) hr hm.aestronglyMeasurable⟩
  · exact (sample_sq_error (MeasurePreserving.id _) D EventuallyEq.rfl).2.trans hd
  · intro g C hg
    obtain ⟨Dₙ, hn, ht⟩ := hu g C hg
    rw [Lp.tendsto_Lp_iff_tendsto_eLpNorm'] at ht
    exact ht.congr fun n => eLpNorm_congr_ae ((hn n).sub EventuallyEq.rfl)

end DIOL
