import DIOL.Gaussian

/-!
# Reusing two evaluations from one group (Section 3.2)

Rotate the two noises by π/4, then combine their normalized sum with the
independent base variable. The normalized difference remains independent of
this second rotation. The argument applies to each distinct pair separately.
-/

noncomputable section

open Real MeasureTheory ProbabilityTheory ContinuousLinearMap

namespace DIOL

variable {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]

/-- Two OU transitions from the same base, in centered coordinates (u,w₁,w₂). -/
def groupPair (m : X) (t : ℝ) (z : X × X × X) : X × X :=
  (m + exp (-t) • z.1 + (h t / √2) • z.2.1,
   m + exp (-t) • z.1 + (h t / √2) • z.2.2)

private theorem midpoint_angle {t : ℝ} (ht : 0 < t) :
    ∃ θ, q t * cos θ = exp (-t) ∧ q t * sin θ = h t / 2 := by
  have he : exp (-t) ^ 2 = a t := by
    rw [sq, ← exp_add, a]
    congr 1
    ring
  have hq := q_pos t
  have hl : exp (-t) / q t ≤ 1 := by
    rw [div_le_iff₀ hq]
    nlinarith [q_sq t, a_lt_one ht, exp_pos (-t)]
  have hp : 0 < exp (-t) / q t := by positivity
  let θ := arccos (exp (-t) / q t)
  have hc : q t * cos θ = exp (-t) := by
    rw [show cos θ = _ from cos_arccos (by linarith) hl]
    field_simp
  refine ⟨θ, hc, ?_⟩
  have hs : 0 ≤ sin θ := by unfold θ; rw [sin_arccos]; positivity
  have hi : (q t * sin θ) ^ 2 + (q t * cos θ) ^ 2 = q t ^ 2 := by
    rw [mul_pow, mul_pow, ← mul_add, sin_sq_add_cos_sq, mul_one]
  rw [hc, he] at hi
  nlinarith [h_sq ht, q_sq t, h_pos ht, mul_nonneg hq.le hs]

private def combine (θ : ℝ) (z : X × X × X) : X × X :=
  ((rotation θ (z.1, (rotation (π / 4) z.2).1)).1, (rotation (π / 4) z.2).2)

private theorem groupPair_eq (m : X) {t θ : ℝ} (ht : 0 < t)
    (hc : q t * cos θ = exp (-t)) (hs : q t * sin θ = h t / 2) (z : X × X × X) :
    groupPair m t z = endpoints m t (combine θ z) := by
  have hscale : h t / √2 = h t * √2 / 2 := by
    have hr : 0 < √2 := by positivity
    field_simp
    rw [sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  have hmid : q t • (combine θ z).1 =
      exp (-t) • z.1 + (h t / 2) • (rotation (π / 4) z.2).1 := by
    change q t • (cos θ • z.1 + sin θ • (rotation (π / 4) z.2).1) = _
    rw [smul_add, smul_smul, smul_smul, hc, hs]
  rw [endpoints_eq m ht, hmid]
  simp only [combine, groupPair, rotation_apply, cos_pi_div_four, sin_pi_div_four, hscale]
  congr 1 <;> module

variable [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
variable {γ : Measure X} [IsGaussian γ] (hγ : ∫ u, id u ∂γ = 0)
include hγ

private theorem combine_preserving (θ : ℝ) :
    MeasurePreserving (combine θ) (γ.prod (γ.prod γ)) (γ.prod γ) := by
  have hp : MeasurePreserving Prod.fst (γ.prod γ) γ := measurePreserving_fst
  have h₁ := (MeasurePreserving.id γ).prod (rotation_preserving hγ (π / 4))
  have h₂ := (measurePreserving_prodAssoc γ γ γ).symm
  have h₃ := (hp.comp (rotation_preserving hγ θ)).prod (MeasurePreserving.id γ)
  exact h₃.comp (h₂.comp h₁)

/-- Any two distinct samples from one group have the centered endpoint law. -/
theorem groupPair_law (m : X) {t : ℝ} (ht : 0 < t) :
    (γ.prod (γ.prod γ)).map (groupPair m t) = (γ.prod γ).map (endpoints m t) := by
  obtain ⟨θ, hc, hs⟩ := midpoint_angle ht
  have hm : Measurable (endpoints m t) := by unfold endpoints η; fun_prop
  rw [show groupPair m t = endpoints m t ∘ combine θ from funext (groupPair_eq m ht hc hs),
    ← Measure.map_map hm (combine_preserving hγ θ).measurable,
    (combine_preserving hγ θ).map_eq]

/-- The rescaled midpoint has the input law and is independent of the direction. -/
theorem group_recovered_law (m : X) {t : ℝ} (ht : 0 < t) :
    MeasurePreserving (recover m t ∘ groupPair m t) (γ.prod (γ.prod γ))
      ((γ.map (m + ·)).prod γ) := by
  obtain ⟨θ, hc, hs⟩ := midpoint_angle ht
  rw [show groupPair m t = endpoints m t ∘ combine θ from funext (groupPair_eq m ht hc hs)]
  exact (recovered_law m ht).comp (combine_preserving hγ θ)

/-- The same recovered pair in centered coordinates, as used by the L²
representation of the directional derivative. -/
theorem centered_group_law (m : X) {t : ℝ} (ht : 0 < t) :
    MeasurePreserving (fun z =>
      ((recover m t (groupPair m t z)).1 - m, (recover m t (groupPair m t z)).2))
      (γ.prod (γ.prod γ)) (γ.prod γ) := by
  have hm : MeasurePreserving (· - m) (γ.map (m + ·)) γ := by
    refine ⟨by fun_prop, ?_⟩
    rw [Measure.map_map (by fun_prop) (by fun_prop)]
    simp [Function.comp_def]
  exact (hm.prod (MeasurePreserving.id γ)).comp (group_recovered_law hγ m ht)

end DIOL
