import Mathlib.Probability.Moments.Variance
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-!
# Averages within a group (Sections 3.2 and 4)

The two index types are the input labels and the unordered pairs of distinct
labels. All terms may depend on the same random base. Neither the expectation
calculation nor the second-moment estimate uses independence within a group.
-/

noncomputable section

open Finset MeasureTheory ProbabilityTheory

namespace DIOL

/-- Pairs with j < k, counted once. -/
abbrev Pairs (M : ℕ) := {p : Fin M × Fin M // p.1 < p.2}

theorem pairs_nonempty {M : ℕ} (hM : 2 ≤ M) : Nonempty (Pairs M) :=
  ⟨⟨(⟨0, by omega⟩, ⟨1, by omega⟩), by exact Nat.zero_lt_one⟩⟩

namespace Group

variable {I J Ω : Type*} [Fintype I] [Fintype J] [MeasurableSpace Ω]
  {μ : Measure Ω} {X : I → Ω → ℝ} {Y : J → Ω → ℝ}

/-- Arithmetic mean over one finite set of labels. -/
def mean (X : I → Ω → ℝ) (ω : Ω) : ℝ :=
  (Fintype.card I : ℝ)⁻¹ * ∑ i, X i ω

/-- Formula (3.7), with X and Y the squared output and directional errors. -/
def loss (X : I → Ω → ℝ) (Y : J → Ω → ℝ) (weight : ℝ) (ω : Ω) : ℝ :=
  mean X ω + weight * mean Y ω

theorem mean_integrable (hX : ∀ i, Integrable (X i) μ) : Integrable (mean X) μ :=
  (integrable_finset_sum univ (fun i _ => hX i)).const_mul _

theorem mean_memLp (hX : ∀ i, MemLp (X i) 2 μ) : MemLp (mean X) 2 μ :=
  (memLp_finset_sum univ (fun i _ => hX i)).const_mul _

theorem loss_memLp (hX : ∀ i, MemLp (X i) 2 μ) (hY : ∀ j, MemLp (Y j) 2 μ)
    (weight : ℝ) : MemLp (loss X Y weight) 2 μ :=
  (mean_memLp hX).add ((mean_memLp hY).const_mul weight)

variable [Nonempty I] [Nonempty J]

theorem mean_expectation {L : ℝ} (hX : ∀ i, Integrable (X i) μ)
    (hL : ∀ i, (∫ ω, X i ω ∂μ) = L) : (∫ ω, mean X ω ∂μ) = L := by
  have hc : (Fintype.card I : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  unfold mean
  rw [integral_const_mul, integral_finset_sum _ (fun i _ => hX i)]
  simp [hL, hc]

/-- The expectation depends only on the marginal law of each term. -/
theorem expectation {L K : ℝ} (weight : ℝ)
    (hX : ∀ i, Integrable (X i) μ) (hY : ∀ j, Integrable (Y j) μ)
    (hL : ∀ i, (∫ ω, X i ω ∂μ) = L) (hK : ∀ j, (∫ ω, Y j ω ∂μ) = K) :
    (∫ ω, loss X Y weight ω ∂μ) = L + weight * K := by
  unfold loss
  rw [integral_add (mean_integrable hX) ((mean_integrable hY).const_mul weight),
    integral_const_mul, mean_expectation hX hL, mean_expectation hY hK]

omit [MeasurableSpace Ω] in
theorem sq_mean_le (X : I → Ω → ℝ) (ω : Ω) :
    (mean X ω) ^ 2 ≤ mean (fun i x => X i x ^ 2) ω := by
  have hc : 0 < (Fintype.card I : ℝ) := by exact_mod_cast Fintype.card_pos
  have hsum := sum_mul_sq_le_sq_mul_sq univ (fun _ : I => (1 : ℝ)) (fun i => X i ω)
  simp only [one_mul, one_pow, sum_const, card_univ, nsmul_eq_mul, mul_one] at hsum
  unfold mean
  field_simp
  exact hsum

theorem mean_second_moment {A : ℝ} (hX : ∀ i, MemLp (X i) 2 μ)
    (hA : ∀ i, (∫ ω, (X i ω) ^ 2 ∂μ) ≤ A) :
    (∫ ω, (mean X ω) ^ 2 ∂μ) ≤ A := by
  have hc : 0 < (Fintype.card I : ℝ) := by exact_mod_cast Fintype.card_pos
  apply (integral_mono (mean_memLp hX).integrable_sq
    (mean_integrable (fun i => (hX i).integrable_sq)) (sq_mean_le X)).trans
  unfold mean
  rw [integral_const_mul, integral_finset_sum _ (fun i _ => (hX i).integrable_sq)]
  apply (inv_mul_le_iff₀ hc).mpr
  simpa using sum_le_sum (s := univ) (fun i _ => hA i)

/-- A single bound works for every group size under uniform fourth-moment
bounds on the two errors. -/
theorem second_moment {A B : ℝ} (weight : ℝ)
    (hX : ∀ i, MemLp (X i) 2 μ) (hY : ∀ j, MemLp (Y j) 2 μ)
    (hA : ∀ i, (∫ ω, (X i ω) ^ 2 ∂μ) ≤ A)
    (hB : ∀ j, (∫ ω, (Y j ω) ^ 2 ∂μ) ≤ B) :
    (∫ ω, (loss X Y weight ω) ^ 2 ∂μ) ≤ 2 * A + 2 * weight ^ 2 * B := by
  have hx := (mean_memLp hX).integrable_sq.const_mul 2
  have hy := (mean_memLp hY).integrable_sq.const_mul (2 * weight ^ 2)
  apply (integral_mono (loss_memLp hX hY weight).integrable_sq (hx.add hy) ?_).trans
  · simp only [Pi.add_apply]
    rw [integral_add hx hy, integral_const_mul, integral_const_mul]
    exact add_le_add (mul_le_mul_of_nonneg_left (mean_second_moment hX hA) (by norm_num))
      (mul_le_mul_of_nonneg_left (mean_second_moment hY hB) (by positivity))
  · intro ω
    simp only [loss, Pi.add_apply]
    nlinarith [sq_nonneg (mean X ω - weight * mean Y ω)]

end Group
end DIOL
