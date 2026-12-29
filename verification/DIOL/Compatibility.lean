import DIOL.LinearResponse
import Mathlib.MeasureTheory.Function.ConvergenceInMeasure

/-!
# Compatibility with classical directional derivatives (Appendix A)

Convergence of the derivative fields in L² yields a subsequence converging
in the direction space for almost every input. The joint mean-square limit
therefore agrees with the limiting field on almost every fiber.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology

namespace DIOL

variable {X Y V : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
  [MeasurableSpace X] [BorelSpace X]
  [SecondCountableTopology X] [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  [NormedAddCommGroup V] [InnerProductSpace ℝ V]
  {γ : Measure X} [IsGaussian γ] {m : X} {J : V →ₗᵢ[ℝ] Lp Y 2 γ}
  {U : Lp V 2 (γ.map (m + ·))} {D : Lp Y 2 (γ.prod γ)}

/-- The response identity is preserved by mean-square limits. -/
theorem Represents.of_tendsto {Uₙ : ℕ → Lp V 2 (γ.map (m + ·))}
    {Dₙ : ℕ → Lp Y 2 (γ.prod γ)}
    (hu : Tendsto Uₙ atTop (𝓝 U)) (hd : Tendsto Dₙ atTop (𝓝 D))
    (h : ∀ n, Represents m J (Uₙ n) (Dₙ n)) : Represents m J U D := by
  obtain ⟨i, hi, hu'⟩ := (tendstoInMeasure_of_tendsto_Lp hu).exists_seq_tendsto_ae
  obtain ⟨k, hk, hd'⟩ := (tendstoInMeasure_of_tendsto_Lp
    (hd.comp hi.tendsto_atTop)).exists_seq_tendsto_ae
  have hm : MeasurePreserving (m + ·) γ (γ.map (m + ·)) := ⟨by fun_prop, rfl⟩
  have he : ∀ᵐ x ∂γ, ∀ n, (fun v => Dₙ n (x, v)) =ᵐ[γ] J (Uₙ n (m + x)) :=
    ae_all_iff.mpr h
  filter_upwards [hm.quasiMeasurePreserving.ae hu', Measure.ae_ae_of_ae_prod hd', he]
    with x hx hv heq
  let f := fun n => J (Uₙ (i (k n)) (m + x))
  have hl : Tendsto f atTop (𝓝 (J (U (m + x)))) :=
    (J.continuous.tendsto _).comp (hx.comp hk.tendsto_atTop)
  apply tendstoInMeasure_ae_unique _ (tendstoInMeasure_of_tendsto_Lp hl)
  apply tendstoInMeasure_of_tendsto_ae (fun n => Lp.aestronglyMeasurable (f n))
  filter_upwards [hv, ae_all_iff.mpr heq] with v hlim hval
  exact hlim.congr (fun n => hval (i (k n)))

variable {G : Lp Y 2 (γ.map (m + ·))}

theorem WeakDerivative.represents (p : WeakDerivative m J G U D) : Represents m J U D := by
  obtain ⟨_, _, _, _, hu, hd, h⟩ := p
  exact Represents.of_tendsto hu hd (fun n => (h n).represents)

variable [CompleteSpace X] {A : X → X →L[ℝ] Y}

/-- If the classical derivative A has the given Gaussian response, then
the weak directional derivative is evaluation of A on almost every fiber. -/
theorem WeakDerivative.compatible (p : WeakDerivative m J G U D)
    (ha : (fun x => J (U x)) =ᵐ[γ.map (m + ·)] response γ ∘ A) :
    ∀ᵐ x ∂γ, ∀ᵐ v ∂γ, D (x, v) = A (m + x) v := by
  have hm : MeasurePreserving (m + ·) γ (γ.map (m + ·)) := ⟨by fun_prop, rfl⟩
  filter_upwards [p.represents, hm.quasiMeasurePreserving.ae ha] with x hx he
  rw [he] at hx
  exact hx.trans (response_ae γ (A (m + x)))

/-- Joint almost-everywhere version for a measurable classical response. -/
theorem WeakDerivative.compatible_joint (p : WeakDerivative m J G U D)
    (ha : (fun x => J (U x)) =ᵐ[γ.map (m + ·)] response γ ∘ A)
    (hm : AEStronglyMeasurable (fun z : X × X => A (m + z.1) z.2) (γ.prod γ)) :
    D =ᵐ[γ.prod γ] fun z => A (m + z.1) z.2 := by
  refine EventuallyEq.trans ?_ hm.ae_eq_mk.symm
  apply (Measure.ae_prod_iff_ae_ae
    ((Lp.stronglyMeasurable D).measurableSet_eq_fun hm.stronglyMeasurable_mk)).mpr
  filter_upwards [p.compatible ha, Measure.ae_ae_of_ae_prod hm.ae_eq_mk] with x hx he
  filter_upwards [hx, he] with v hv h
  exact hv.trans h

variable [MeasurableSpace Y]

/-- Assumption A.1 in response coordinates. The restriction identity is
an equality in the direction space L²(γ) for almost every input. -/
structure Compatible (m : X) (J : V →ₗᵢ[ℝ] Lp Y 2 γ)
    (G : Lp Y 2 (γ.map (m + ·))) (U : Lp V 2 (γ.map (m + ·))) (g : X → Y) : Prop where
  measurable : Measurable g
  representative : G =ᵐ[γ.map (m + ·)] g
  differentiable : ∀ᵐ x ∂γ.map (m + ·), DifferentiableAt ℝ g x
  restriction : (fun x => J (U x)) =ᵐ[γ.map (m + ·)] response γ ∘ fderiv ℝ g
  joint : Measurable (fun z : X × X => fderiv ℝ g z.1 z.2)

/-- The classical identity of Lemma A.2 for Gaussian inputs. Under the compatibility condition on
a representative g, the response is the classical derivative applied to v.
As in Assumption A.1, fderiv is zero off the differentiability set. -/
theorem WeakDerivative.classical [BorelSpace Y] [SecondCountableTopology Y]
    (p : WeakDerivative m J G U D) {g : X → Y} (h : Compatible m J G U g) :
    ∀ᵐ z ∂(γ.map (m + ·)).prod γ, D (z.1 - m, z.2) = fderiv ℝ g z.1 z.2 := by
  have hs : MeasurePreserving (· - m) (γ.map (m + ·)) γ := by
    refine ⟨by fun_prop, ?_⟩
    rw [Measure.map_map (by fun_prop) (by fun_prop)]
    simp [Function.comp_def]
  have hm : Measurable (fun z : X × X => (m + z.1, z.2)) := by fun_prop
  have hj := p.compatible_joint h.restriction (h.joint.comp hm).aestronglyMeasurable
  filter_upwards [(hs.prod (MeasurePreserving.id γ)).quasiMeasurePreserving.ae hj] with z hz
  simpa [add_sub_cancel] using hz

end DIOL
