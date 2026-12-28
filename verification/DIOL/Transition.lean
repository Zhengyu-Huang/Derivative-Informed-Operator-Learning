import DIOL.OrnsteinUhlenbeck
import Mathlib.Analysis.NormedSpace.HahnBanach.Separation

/-!
# Averaging affine changes of the input

A closed linear graph is preserved by integration. We use scalar tests and
Fubini, so the argument needs no choice of jointly measurable representatives
for a family of equivalence classes.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Real InnerProductSpace ContinuousLinearMap
open scoped RealInnerProductSpace

namespace DIOL

variable {X Y V : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
  [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] [CompleteSpace Y]
  [NormedAddCommGroup V] [InnerProductSpace ℝ V] [CompleteSpace V]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)

/-- At fixed noise v the transition is an affine map of x. -/
def transition (r : ℝ) (v x : X) := m + r • (x - m) + sin (arccos r) • v

private theorem ou_test {r : ℝ} (hr : r ∈ Set.Icc (-1 : ℝ) 1)
    {G : Lp Y 2 (γ.map (m + ·))} {g : X → Y} (hg : G =ᵐ[γ.map (m + ·)] g)
    (F : X → Lp Y 2 (γ.map (m + ·))) (hf : ∀ v, F v =ᵐ[γ.map (m + ·)] g ∘ transition m r v)
    (L : Lp Y 2 (γ.map (m + ·))) :
    Integrable (fun v => ⟪L, F v⟫) γ ∧ ⟪L, ou hγ m r G⟫ = ∫ v, ⟪L, F v⟫ ∂γ := by
  let f := fun z : X × X => ⟪L (m + z.1), g (transition m r z.2 (m + z.1))⟫
  have he : (fun z => ⟪output hγ m L 0 z, output hγ m G (arccos r) z⟫) =ᵐ[γ.prod γ] f := by
    filter_upwards [output_ae hγ m L 0, output_rep hγ m hg (arccos r)] with z h₁ h₂
    simp only [h₁, h₂, f, Function.comp_apply, η, rotation_apply, cos_zero, sin_zero,
      one_smul, zero_smul, add_zero, cos_arccos hr.1 hr.2, transition, add_sub_cancel_left,
      add_assoc]
  have hi : Integrable f (γ.prod γ) := (L2.integrable_inner _ _).congr he
  have ha (v : X) : (∫ u, f (u, v) ∂γ) = ⟪L, F v⟫ := by
    have hm : MeasurePreserving (m + ·) γ (γ.map (m + ·)) := ⟨by fun_prop, rfl⟩
    rw [L2.inner_def, integral_map hm.measurable.aemeasurable
      (L2.integrable_inner L (F v)).aestronglyMeasurable]
    apply integral_congr_ae
    filter_upwards [hm.quasiMeasurePreserving.ae (hf v)] with u hu
    exact congrArg (fun y : Y => ⟪L (m + u), y⟫) hu.symm
  refine ⟨hi.integral_prod_right.congr (ae_of_all _ ha), ?_⟩
  rw [ou_pairing, correlation, L2.inner_def, integral_congr_ae he, integral_prod_symm _ hi]
  exact integral_congr_ae (ae_of_all _ ha)

/-- If each affine pullback belongs to the graph with the chain-rule
factor r on its field, the averaged pair belongs to the same graph. -/
theorem ou_mem_closed_graph {r : ℝ} (hr : r ∈ Set.Icc (-1 : ℝ) 1)
    (Γ : Submodule ℝ (Lp Y 2 (γ.map (m + ·)) × Lp V 2 (γ.map (m + ·))))
    (hc : IsClosed (Γ : Set (Lp Y 2 (γ.map (m + ·)) × Lp V 2 (γ.map (m + ·)))))
    {G : Lp Y 2 (γ.map (m + ·))} {U : Lp V 2 (γ.map (m + ·))}
    {g : X → Y} {u : X → V} (hg : G =ᵐ[γ.map (m + ·)] g) (hu : U =ᵐ[γ.map (m + ·)] u)
    (ha : ∀ v, ∃ (F : Lp Y 2 (γ.map (m + ·))) (T : Lp V 2 (γ.map (m + ·))),
      F =ᵐ[γ.map (m + ·)] g ∘ transition m r v ∧
      T =ᵐ[γ.map (m + ·)] u ∘ transition m r v ∧ (F, r • T) ∈ Γ) :
    (ou hγ m r G, r • ou hγ m r U) ∈ Γ := by
  choose F T hF hT hin using ha
  by_contra hn
  obtain ⟨l, c, hl, hgt⟩ := geometric_hahn_banach_closed_point Γ.convex hc hn
  obtain ⟨L, hL⟩ := (toDual ℝ _).surjective (l.comp (inl ℝ _ _))
  obtain ⟨K, hK⟩ := (toDual ℝ _).surjective (l.comp (inr ℝ _ _))
  have decomp (a b) : l (a, r • b) = ⟪L, a⟫ + r * ⟪K, b⟫ := by
    rw [← toDual_apply, ← toDual_apply, hL, hK, comp_apply, comp_apply,
      inl_apply, inr_apply, ← smul_eq_mul, ← map_smul, ← map_add]
    simp
  obtain ⟨hi, he⟩ := ou_test hγ m hr hg F hF L
  obtain ⟨hj, hf⟩ := ou_test hγ m hr hu T hT K
  apply hgt.not_ge
  rw [decomp, he, hf, ← integral_const_mul, ← integral_add hi (hj.const_mul r)]
  have hle := integral_mono (hi.add (hj.const_mul r)) (integrable_const c)
    (fun v => (decomp _ _).ge.trans (hl _ (hin v)).le)
  simpa using hle

end DIOL
