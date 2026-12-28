import DIOL.GaussianL2

/-!
# Testing a rotated output against a linear response

Write y = cos(s) x + sin(s) v in centered coordinates. Introduce an independent
direction w and rotate (y,w) through an angle u. The coefficients of (v,w) in
the new input are a = cos(u) sin(s) and b = sin(u). The perpendicular direction
a w − b v changes sign under a reflection that fixes the input. Differentiating
the resulting zero inner product at u = 0 gives the linear test of Appendix B.1.
This choice of rotation only needs the mean-square derivative at angle zero.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Real ContinuousLinearMap
open scoped RealInnerProductSpace

namespace DIOL

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
  [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0)

private theorem align_angle (a b : ℝ) : ∃ θ, a * sin θ + b * cos θ = 0 := by
  by_cases ha : a = 0
  · exact ⟨π / 2, by simp [ha]⟩
  refine ⟨arctan (-b / a), ?_⟩
  rw [sin_arctan, cos_arctan]
  have : 0 < √(1 + (-b / a) ^ 2) := by positivity
  field_simp
  ring

include hγ in
/-- The perpendicular response is odd in a fresh Gaussian direction. -/
private theorem perpendicular {F G : Lp Y 2 ((γ.prod γ).prod γ)}
    (a b : ℝ) (A : X → X →L[ℝ] Y) (g : X → X → Y)
    (hF : F =ᵐ[(γ.prod γ).prod γ] fun z => A z.1.1 (a • z.2 - b • z.1.2))
    (hG : G =ᵐ[(γ.prod γ).prod γ] fun z => g z.1.1 (a • z.1.2 + b • z.2)) :
    ⟪F, G⟫ = 0 := by
  obtain ⟨θ, hθ⟩ := align_angle a b
  let T := fun z : X × X × X => ((z.1, (rotation θ z.2).1), (rotation θ z.2).2)
  let R := fun z : X × X × X => (z.1, z.2.1, -z.2.2)
  have hT : MeasurePreserving T (γ.prod (γ.prod γ)) ((γ.prod γ).prod γ) :=
    (measurePreserving_prodAssoc γ γ γ).symm.comp
      ((MeasurePreserving.id γ).prod (rotation_preserving hγ θ))
  have hR : MeasurePreserving R (γ.prod (γ.prod γ)) (γ.prod (γ.prod γ)) :=
    (MeasurePreserving.id γ).prod ((MeasurePreserving.id γ).prod (neg_preserving hγ))
  let P := Lp.compMeasurePreservingₗᵢ (E := Y) (p := 2) ℝ T hT
  let N := Lp.compMeasurePreservingₗᵢ (E := Y) (p := 2) ℝ (T ∘ R) (hT.comp hR)
  have hodd : N F = -(P F) := by
    apply Lp.ext
    filter_upwards [Lp.coeFn_compMeasurePreserving F (hT.comp hR),
      Lp.coeFn_compMeasurePreserving F hT, (hT.comp hR).quasiMeasurePreserving.ae hF,
      hT.quasiMeasurePreserving.ae hF, Lp.coeFn_neg (P F)] with z hn hp h₁ h₂ hneg
    refine (hn.trans h₁).trans (Eq.trans ?_ (hneg.trans (congrArg Neg.neg (hp.trans h₂))).symm)
    simp only [Function.comp_apply, T, R, rotation_apply, ← map_neg]
    congr 1
    match_scalars <;> linarith
  have heven : N G = P G := by
    apply Lp.ext
    filter_upwards [Lp.coeFn_compMeasurePreserving G (hT.comp hR),
      Lp.coeFn_compMeasurePreserving G hT, (hT.comp hR).quasiMeasurePreserving.ae hG,
      hT.quasiMeasurePreserving.ae hG] with z hn hp h₁ h₂
    refine (hn.trans h₁).trans (Eq.trans ?_ (hp.trans h₂).symm)
    simp only [Function.comp_apply, T, R, rotation_apply]
    congr 1
    match_scalars <;> linarith
  have he := N.inner_map_map F G
  rw [hodd, heven, inner_neg_left, P.inner_map_map] at he
  linarith

/-- Pull a directional response back to the rotated input and an independent w. -/
def fresh (s : ℝ) : Lp Y 2 (γ.prod γ) →ₗᵢ[ℝ] Lp Y 2 ((γ.prod γ).prod γ) :=
  Lp.compMeasurePreservingₗᵢ ℝ _ (((measurePreserving_fst.comp
    (rotation_preserving hγ s))).prod (MeasurePreserving.id γ))

theorem fresh_ae (s : ℝ) (D : Lp Y 2 (γ.prod γ)) :
    fresh hγ s D =ᵐ[(γ.prod γ).prod γ] fun z => D ((rotation s z.1).1, z.2) :=
  Lp.coeFn_compMeasurePreserving D _

theorem fresh_rep (s : ℝ) (D : Lp Y 2 (γ.prod γ)) {d : X × X → Y} (hd : D =ᵐ[γ.prod γ] d) :
    fresh hγ s D =ᵐ[(γ.prod γ).prod γ] fun z => d ((rotation s z.1).1, z.2) :=
  (fresh_ae hγ s D).trans ((((measurePreserving_fst.comp
    (rotation_preserving hγ s))).prod (MeasurePreserving.id γ)).quasiMeasurePreserving.ae hd)

variable (m : X) {S D : Lp Y 2 (γ.prod γ)} {G : Lp Y 2 (γ.map (m + ·))}

/-- The mixed term with a linear response S. The two terms on the right
are evaluated along the same independent direction w. -/
theorem gaussian_linear_test (A : X → X →L[ℝ] Y)
    (hS : S =ᵐ[γ.prod γ] fun z => A (m + z.1) z.2)
    (hD : HasDerivAt (output hγ m G) D 0) (s : ℝ) :
    ⟪S, output hγ m G s⟫ = sin s * ⟪fresh hγ 0 S, fresh hγ s D⟫ := by
  have hf : MeasurePreserving Prod.fst ((γ.prod γ).prod γ) (γ.prod γ) := measurePreserving_fst
  let P := Lp.compMeasurePreservingₗᵢ (E := Y) (p := 2) ℝ _ hf
  let W := fun u : ℝ => (cos u * sin s) • fresh hγ 0 S - sin u • P S
  let U := fun u : ℝ => fresh hγ s (output hγ m G u)
  have hW : HasDerivAt W (-(P S)) 0 := by
    simpa using ((((hasDerivAt_cos 0).mul_const (sin s)).smul_const (fresh hγ 0 S)).sub
      ((hasDerivAt_sin 0).smul_const (P S)))
  have hU : HasDerivAt U (fresh hγ s D) 0 :=
    (fresh (Y := Y) hγ s).toContinuousLinearMap.hasFDerivAt.comp_hasDerivAt 0 hD
  have hz (u : ℝ) : ⟪W u, U u⟫ = 0 := by
    apply perpendicular hγ (cos u * sin s) (sin u) (fun x => A (m + x))
      (fun x y => G (m + ((cos u * cos s) • x + y)))
    · filter_upwards [Lp.coeFn_sub ((cos u * sin s) • fresh hγ 0 S) (sin u • P S),
        Lp.coeFn_smul (cos u * sin s) (fresh hγ 0 S), Lp.coeFn_smul (sin u) (P S),
        fresh_rep hγ 0 S hS, Lp.coeFn_compMeasurePreserving S hf, hf.quasiMeasurePreserving.ae hS]
        with z he h₁ h₂ h₃ h₄ h₅
      refine he.trans ?_
      rw [Pi.sub_apply, h₁, h₂, Pi.smul_apply, Pi.smul_apply, h₃,
        show P S z = _ from h₄.trans h₅]
      simp [rotation_apply]
    · filter_upwards [fresh_rep hγ s _ (output_ae hγ m G u)] with z hz
      refine hz.trans ?_
      simp only [Function.comp_apply, η, rotation_apply]
      congr 2
      module
  have hu : U 0 = P (output hγ m G s) := by
    apply Lp.ext
    filter_upwards [fresh_rep hγ s _ (output_ae hγ m G 0),
      Lp.coeFn_compMeasurePreserving (output hγ m G s) hf,
      hf.quasiMeasurePreserving.ae (output_ae hγ m G s)] with z he h₁ h₂
    refine he.trans (Eq.trans ?_ (h₁.trans h₂).symm)
    simp [η, rotation_apply]
  have hd := linear_test_of_rotation hW hU hz
  rwa [hu, P.inner_map_map, show W 0 = sin s • fresh hγ 0 S by simp [W],
    real_inner_smul_left] at hd

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- A field U represents the linear response D via the fiberwise isometry J.
Elements of V can be viewed as Hilbert–Schmidt operators along the
Cameron–Martin embedding. -/
def Represents (J : V →ₗᵢ[ℝ] Lp Y 2 γ) (U : Lp V 2 (γ.map (m + ·)))
    (D : Lp Y 2 (γ.prod γ)) : Prop :=
  ∀ᵐ x ∂γ, (fun v => D (x, v)) =ᵐ[γ] J (U (m + x))

variable {J : V →ₗᵢ[ℝ] Lp Y 2 γ} {U T : Lp V 2 (γ.map (m + ·))}

private theorem Represents.fiber (hD : Represents m J U D) (s : ℝ) :
    ∀ᵐ z ∂γ.prod γ, (fun w => fresh hγ s D (z, w)) =ᵐ[γ] J (U (η m s z)) := by
  have h := measurePreserving_fst.comp (rotation_preserving hγ s)
  filter_upwards [Measure.ae_ae_of_ae_prod (fresh_ae hγ s D),
    h.quasiMeasurePreserving.ae hD] with z he hz
  filter_upwards [he, hz] with w hw hw'
  exact hw.trans hw'

/-- Integrating over w gives the inner product of the two derivative fields. -/
theorem Represents.inner (hS : Represents m J T S) (hD : Represents m J U D) (s : ℝ) :
    ⟪fresh hγ 0 S, fresh hγ s D⟫ = correlation hγ m T U (cos s) := by
  have h := output_hasCorrelation hγ m U T 0 s
  rw [sub_zero] at h
  rw [← h, L2.inner_def, L2.inner_def, integral_prod _ (L2.integrable_inner _ _)]
  apply integral_congr_ae
  filter_upwards [hS.fiber hγ m 0, hD.fiber hγ m s,
    output_ae hγ m T 0, output_ae hγ m U s] with z h₁ h₂ h₃ h₄
  rw [h₃, h₄, ← J.inner_map_map, L2.inner_def]
  apply integral_congr_ae
  filter_upwards [h₁, h₂] with w hw₁ hw₂
  exact congrArg₂ (fun a b : Y => ⟪a, b⟫) hw₁ hw₂

include hγ in
theorem Represents.norm (hD : Represents m J U D) : ‖D‖ = ‖U‖ := by
  have he := hD.inner hγ m hD 0
  rw [LinearIsometry.inner_map_map, cos_zero, correlation, arccos_one,
    real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, output_norm] at he
  exact (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp he

end DIOL
