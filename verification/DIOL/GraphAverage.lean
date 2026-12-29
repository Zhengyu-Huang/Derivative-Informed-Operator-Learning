import DIOL.SobolevGraph
import DIOL.Transition

/-!
# The OU chain rule on the cylindrical closure

Fix the Gaussian perturbation before averaging. The pullback of a cylindrical
map is cylindrical, and the ordinary chain rule multiplies its derivative by
the correlation. The closed derivative graph passes this identity first to
the Gaussian average, then to Sobolev limits.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Real Filter Topology

namespace DIOL

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)
  {G : Lp Y 2 (γ.map (m + ·))} {U : Lp (Lp Y 2 γ) 2 (γ.map (m + ·))}

omit [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X] in
private theorem transition_affine (r : ℝ) (v x : X) :
    transition m r v x =
      (r • ContinuousLinearMap.id ℝ X) x + (m - r • m + sin (arccos r) • v) := by
  simp only [transition, ContinuousLinearMap.smul_apply, ContinuousLinearMap.id_apply, smul_sub]
  abel

private theorem affine_pair {g : X → Y} (hg : Cylindrical g) (r : ℝ) (v : X) :
    ∃ (F : Lp Y 2 (γ.map (m + ·))) (T : Lp (Lp Y 2 γ) 2 (γ.map (m + ·))),
      F =ᵐ[γ.map (m + ·)] g ∘ transition m r v ∧
      T =ᵐ[γ.map (m + ·)] (response γ ∘ fderiv ℝ g) ∘ transition m r v ∧
      (F, r • T) ∈ sobolevGraph m γ Y := by
  let L := r • ContinuousLinearMap.id ℝ X
  let c := m - r • m + sin (arccos r) • v
  have ht : transition m r v = fun x => L x + c := funext (transition_affine m r v)
  rw [ht]
  let f := fun x => g (L x + c)
  let a := fun x => response γ (fderiv ℝ g (L x + c))
  obtain ⟨hd, hc, C, hb, hk⟩ := hg.regular
  have hf : Continuous f := hg.smooth.continuous.comp (L.continuous.add continuous_const)
  have ha : Continuous a := (response γ).continuous.comp (hc.comp
    (L.continuous.add continuous_const))
  have hF : MemLp f 2 (γ.map (m + ·)) :=
    MemLp.of_bound hf.aestronglyMeasurable C (ae_of_all _ fun _ => hb _)
  have hT : MemLp a 2 (γ.map (m + ·)) :=
    MemLp.of_bound ha.aestronglyMeasurable (‖response (Y := Y) γ‖ * C)
      (ae_of_all _ fun x => ((response γ).le_opNorm _).trans
        (mul_le_mul_of_nonneg_left (hk (L x + c)) (norm_nonneg _)))
  refine ⟨_, _, hF.coeFn_toLp, hT.coeFn_toLp, (cylindricalGraph m γ Y).le_topologicalClosure
    ⟨_, hg.affine L c, hF.coeFn_toLp, ?_⟩⟩
  filter_upwards [Lp.coeFn_smul r (hT.toLp a), hT.coeFn_toLp] with x hs hx
  have he : fderiv ℝ f x = r • fderiv ℝ g (L x + c) := by
    have hh : HasFDerivAt f ((fderiv ℝ g (L x + c)).comp L) x :=
      (hd _).comp x (L.hasFDerivAt.add_const c)
    rw [hh.fderiv]
    ext
    simp [L]
  refine hs.trans ?_
  change r • hT.toLp a x = response γ (fderiv ℝ f x)
  rw [hx, he, map_smul]

variable [CompleteSpace Y]

/-- Commutation with the weak derivative, including the factor r. -/
theorem HasGradient.ou_gradient (p : HasGradient m G U) {r : ℝ} (hr : r ∈ Set.Icc (-1 : ℝ) 1) :
    HasGradient m (DIOL.ou hγ m r G) (r • DIOL.ou hγ m r U) := by
  obtain ⟨Gₙ, Uₙ, hG, hU, h⟩ := (hasGradient_iff m).mp p
  have h₁ := ((DIOL.ou hγ m r).continuous.tendsto _).comp hG
  have h₂ := ((DIOL.ou hγ m r).continuous.tendsto _).comp hU
  refine (cylindricalGraph m γ Y).isClosed_topologicalClosure.mem_of_tendsto
    (h₁.prodMk_nhds (tendsto_const_nhds.smul h₂)) (Eventually.of_forall fun n => ?_)
  obtain ⟨g, hg, hG', hU'⟩ := h n
  exact ou_mem_closed_graph hγ m hr (sobolevGraph m γ Y)
    (cylindricalGraph m γ Y).isClosed_topologicalClosure hG' hU' (affine_pair m hg r)

/-- Rescaling the OU average cancels exactly the factor from the chain rule. -/
theorem HasGradient.averaged (p : HasGradient m G U) {t : ℝ} (ht : 0 < t) :
    HasGradient m ((q t)⁻¹ • ou hγ m (q t) G) (ou hγ m (q t) U) := by
  have hr : q t ∈ Set.Icc (-1 : ℝ) 1 := ⟨by linarith [q_pos t], (q_lt_one ht).le⟩
  have h := (p.ou_gradient hγ m hr).smul m (q t)⁻¹
  rwa [inv_smul_smul₀ (q_pos t).ne'] at h

end DIOL
