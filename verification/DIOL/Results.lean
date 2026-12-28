import DIOL.Consistency
import DIOL.GroupLaw
import DIOL.Sobolev

/-!
# Finite differences and consistency for weakly differentiable operators

These statements specialize the correlation estimates to weak derivatives.
The group labels may be any nonempty finite sets. For groups of size M ≥ 2,
use Fin M for observations and Pairs M for distinct pairs.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology Real
open scoped RealInnerProductSpace

namespace DIOL.WeakDerivative

variable {X Y V W R : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  [NormedAddCommGroup V] [InnerProductSpace ℝ V]
  [NormedAddCommGroup W] [InnerProductSpace ℝ W]
  [NormedAddCommGroup R] [InnerProductSpace ℝ R]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)
  {J : V →ₗᵢ[ℝ] Lp Y 2 γ} {J₂ : W →ₗᵢ[ℝ] Lp V 2 γ} {J₃ : R →ₗᵢ[ℝ] Lp W 2 γ}
  {F G : Lp Y 2 (γ.map (m + ·))} {T U : Lp V 2 (γ.map (m + ·))}
  {T₂ U₂ : Lp W 2 (γ.map (m + ·))} {U₃ : Lp R 2 (γ.map (m + ·))}
  {S D : Lp Y 2 (γ.prod γ)} {S₂ D₂ : Lp V 2 (γ.prod γ)} {D₃ : Lp W 2 (γ.prod γ)}
  {t weight : ℝ}

/-- Stability with constant one and strong convergence (Lemma 3.1). -/
theorem finite_difference (p : WeakDerivative m J G U D) :
    (∀ t > 0, ‖Q (output hγ m G) t‖ ^ 2 ≤ ‖U‖ ^ 2) ∧
    Tendsto (Q (output hγ m G)) (𝓝[>] 0) (𝓝 D) := by
  have h := p.firstOrder hγ m
  refine ⟨fun _ ht => (h.stability ht).trans_eq ?_, h.convergence⟩
  rw [h.isometry, correlation_one, real_inner_self_eq_norm_sq]

/-- First-order error in L² under two weak derivatives. -/
theorem first_order_rate (p : WeakDerivative m J G U D) (p₂ : WeakDerivative m J₂ U U₂ D₂)
    (ht : 0 < t) :
    ‖Q (output hγ m G) t - D‖ ^ 2 ≤ h t ^ 2 / 2 * ‖U₂‖ ^ 2 := by
  have h₂ := p₂.firstOrder hγ m
  have h := (p.firstOrder hγ m).first_order_rate ht h₂.step h₂.maximum
  rw [correlation_one, real_inner_self_eq_norm_sq] at h
  linarith [mul_le_mul_of_nonneg_right (one_sub_q_le ht) (sq_nonneg ‖U₂‖)]

/-- Second-order error in L² under three weak derivatives. -/
theorem second_order_rate (p : WeakDerivative m J G U D) (p₂ : WeakDerivative m J₂ U U₂ D₂)
    (p₃ : WeakDerivative m J₃ U₂ U₃ D₃) (ht : 0 < t) :
    ‖Q (output hγ m G) t - D‖ ^ 2 ≤
      h t ^ 4 * (‖U₂‖ ^ 2 / 16 + ‖U₃‖ ^ 2 / 24) := by
  have h₂ := p₂.firstOrder hγ m
  have h₃ := p₃.firstOrder hγ m
  have he := (p.firstOrder hγ m).second_order_rate ht h₂.step h₃.step h₂.maximum h₃.maximum
  simp only [correlation_one, real_inner_self_eq_norm_sq] at he
  have hq := pow_le_pow_left₀ (sub_nonneg.mpr (q_lt_one ht).le) (one_sub_q_le ht) 2
  linarith [mul_le_mul_of_nonneg_right hq (sq_nonneg ‖U₂‖)]

/-- The population part of the error in Theorem 4.4. -/
theorem bias_bound (p : WeakDerivative m J G U D) (p₂ : WeakDerivative m J₂ U U₂ D₂)
    (r : WeakDerivative m J F T S) (r₂ : WeakDerivative m J₂ T T₂ S₂)
    (ht : 0 < t) (hw : 0 ≤ weight) (L : ℝ) :
    |loss L weight (Q (output hγ m G) t) S - loss L weight D S| ≤
      weight * (‖U₂‖ ^ 2 / 4 + ‖T₂‖ * ‖U₂‖ / 2) * h t ^ 2 := by
  have h₂ := p₂.firstOrder hγ m
  have hd : ⟪S, D⟫ = correlation hγ m T U 1 := by rw [correlation_one, r.pairing hγ m p]
  have he := (p.firstOrder hγ m).bias_bound ht L hw h₂.step h₂.maximum (r.test hγ m p) hd
    (r₂.step hγ m p₂) (fun u _ => correlation_bound hγ m T₂ U₂ u)
  rwa [correlation_one, real_inner_self_eq_norm_sq] at he

variable {Ω I K : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
  [Fintype I] [Fintype K] [Nonempty I] [Nonempty K]

/-- Theorem 4.1 for the sampled loss. It suffices to specify the marginals of
the first group, together with independence and equal laws across groups. -/
theorem consistency (p : WeakDerivative m J G U D) (F : Lp Y 2 (γ.map (m + ·)))
    (S : Lp Y 2 (γ.prod γ)) {x : ℕ → I → Ω → X} {z : ℕ → K → Ω → X × X}
    (hx : ∀ i, MeasurePreserving (x 0 i) μ (γ.map (m + ·)))
    (hz : ∀ k, MeasurePreserving (z 0 k) μ (γ.prod γ))
    (hg : Groups (fun n => sampledLoss m G F S t weight (x n) (z n)) μ Set.univ) :
    let L := fun s => loss (‖G - F‖ ^ 2) weight (Q (output hγ m G) s) S
    let Xg := fun n => sampledLoss m G F S t weight (x n) (z n)
    (∀ N : ℕ, 0 < N → (∫ ω, empirical Xg N ω ∂μ) = L t) ∧
    (∀ᵐ ω ∂μ, Tendsto (fun N => empirical Xg N ω) atTop (𝓝 (L t))) ∧
    Tendsto L (𝓝[>] 0) (𝓝 (loss (‖G - F‖ ^ 2) weight D S)) := by
  obtain ⟨hi, hm⟩ := group_expectation hγ m G F S t weight hx hz
  exact DIOL.consistency (p.firstOrder hγ m) _ weight S hg hi hm

end DIOL.WeakDerivative
