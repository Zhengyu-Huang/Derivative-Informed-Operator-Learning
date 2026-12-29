import DIOL.Sobolev

/-!
# Realizing derivative fields by Gaussian responses

Represent a derivative at a fixed input by the function v ↦ A v in L²(γ).
In these coordinates J is the identity. The covariance calculation shows
that the resulting norm is exactly the Hilbert–Schmidt norm along ι.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology
open scoped RealInnerProductSpace

namespace DIOL

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  (γ : Measure X) [IsGaussian γ]

/-- A continuous linear map from bounded operators to Gaussian responses. -/
def response : (X →L[ℝ] Y) →L[ℝ] Lp Y 2 γ :=
  let v := (IsGaussian.memLp_id γ 2 (by simp)).toLp id
  let L : (X →L[ℝ] Y) →ₗ[ℝ] Lp Y 2 γ :=
    { toFun := fun A => A.compLp v
      map_add' := fun A B => A.add_compLp B v
      map_smul' := fun c A => ContinuousLinearMap.smul_compLp c A v }
  L.mkContinuous ‖v‖ fun A => (A.norm_compLp_le v).trans_eq (mul_comm _ _)

theorem response_ae (A : X →L[ℝ] Y) : response γ A =ᵐ[γ] A := by
  let h := IsGaussian.memLp_id γ 2 (by simp)
  filter_upwards [A.coeFn_compLp (h.toLp id), h.coeFn_toLp] with v ha hv
  exact ha.trans (congrArg A hv)

/-- The squared norm in response coordinates equals the squared
Hilbert–Schmidt norm along the embedding. -/
theorem response_norm_sq {H ι κ : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [Countable ι] (b : HilbertBasis ι ℝ Y) (e : HilbertBasis κ ℝ H) (iota : H →L[ℝ] X)
    (hcov : ∀ L : X →L[ℝ] ℝ, HasSum (fun j => L (iota (e j)) ^ 2)
      (∫ v, L v ^ 2 ∂γ)) (A : X →L[ℝ] Y) :
    ‖response γ A‖ ^ 2 = ∑' j, ‖A (iota (e j))‖ ^ 2 := by
  rw [(gaussian_isometry b e iota γ hcov A).tsum_eq, ← real_inner_self_eq_norm_sq, L2.inner_def]
  apply integral_congr_ae
  filter_upwards [response_ae γ A] with v hv
  rw [real_inner_self_eq_norm_sq, hv]

/-- Construct the operator, derivative field and joint directional response
of a bounded C¹ map with bounded derivative. -/
theorem smooth_operator (m : X) (g : X → Y) (A : X → X →L[ℝ] Y)
    (ha : ∀ x, HasFDerivAt g (A x) x) (hc : Continuous A)
    {C : ℝ} (hg : ∀ x, ‖g x‖ ≤ C) (hb : ∀ x, ‖A x‖ ≤ C) :
    ∃ (G : Lp Y 2 (γ.map (m + ·))) (U : Lp (Lp Y 2 γ) 2 (γ.map (m + ·)))
      (D : Lp Y 2 (γ.prod γ)),
      G =ᵐ[γ.map (m + ·)] g ∧ U =ᵐ[γ.map (m + ·)] (response γ ∘ A) ∧
      D =ᵐ[γ.prod γ] (fun z => A (m + z.1) z.2) ∧
      SmoothData m LinearIsometry.id G U D := by
  have cg : Continuous g := continuous_iff_continuousAt.mpr fun x => (ha x).continuousAt
  let u := response γ ∘ A
  let d := fun z : X × X => A (m + z.1) z.2
  let ρ := γ.map (m + ·)
  have cu : Continuous u := (response γ).continuous.comp hc
  have cd : Continuous d := by unfold d; fun_prop
  have hu (x : X) : ‖u x‖ ≤ ‖response (Y := Y) γ‖ * C :=
    ((response γ).le_opNorm (A x)).trans (mul_le_mul_of_nonneg_left (hb x) (norm_nonneg _))
  have hg' : MemLp g 2 ρ := MemLp.of_bound cg.aestronglyMeasurable C (ae_of_all _ hg)
  have hu' : MemLp u 2 ρ := MemLp.of_bound cu.aestronglyMeasurable _ (ae_of_all _ hu)
  have hd : MemLp d 2 (γ.prod γ) := by
    have hv := ((IsGaussian.memLp_id γ 2 (by simp)).norm.comp_measurePreserving
      (measurePreserving_snd (μ := γ) (ν := γ))).const_mul C
    exact hv.mono' cd.aestronglyMeasurable (ae_of_all _ fun z =>
      ((A _).le_opNorm _).trans (mul_le_mul_of_nonneg_right (hb _) (norm_nonneg _)))
  let G := hg'.toLp g
  let U := hu'.toLp u
  let D := hd.toLp d
  have hdata : SmoothData m LinearIsometry.id G U D := by
    refine ⟨?_, ⟨g, A, C, hg'.coeFn_toLp, hd.coeFn_toLp, ha, hg, hb⟩,
      ⟨u, _, hu'.coeFn_toLp, cu, hu⟩⟩
    have hx : MeasurePreserving (m + ·) γ ρ := ⟨by fun_prop, rfl⟩
    filter_upwards [hx.quasiMeasurePreserving.ae hu'.coeFn_toLp,
      Measure.ae_ae_of_ae_prod hd.coeFn_toLp] with x hx' hd'
    change (fun v => D (x, v)) =ᵐ[γ] U (m + x)
    rw [show U (m + x) = u (m + x) from hx']
    filter_upwards [hd', response_ae γ (A (m + x))] with v hv he
    exact hv.trans he.symm
  exact ⟨G, U, D, hg'.coeFn_toLp, hu'.coeFn_toLp, hd.coeFn_toLp, hdata⟩

end DIOL
