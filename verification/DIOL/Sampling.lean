import Mathlib.Probability.StrongLaw
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-!
# Averaging the group losses

The strong law concerns fixed t and M. The mean-square identity is a separate
finite-sample result. Pairwise independence of the groups suffices for both.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Finset Filter Topology Real

namespace DIOL

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
  {X : ℕ → Ω → ℝ} {N : ℕ}

/-- The empirical FD loss over N groups. -/
def empirical (X : ℕ → Ω → ℝ) (N : ℕ) (ω : Ω) : ℝ :=
  (∑ i ∈ range N, X i ω) / (N : ℝ)

/-- Hypotheses on whole groups. There is no condition on pairs within one group. -/
structure Groups (X : ℕ → Ω → ℝ) (μ : Measure Ω) (s : Set ℕ) : Prop where
  independent : s.Pairwise (fun i j => IndepFun (X i) (X j) μ)
  sameLaw : ∀ i ∈ s, IdentDistrib (X i) (X 0) μ μ

namespace Groups

theorem take (g : Groups X μ Set.univ) (N : ℕ) : Groups X μ (Set.Iio N) :=
  ⟨g.independent.mono (Set.subset_univ _), fun i _ => g.sameLaw i trivial⟩

/-- Almost sure convergence of the average of integrable group losses. -/
theorem strong_law (g : Groups X μ Set.univ) (hi : Integrable (X 0) μ) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => empirical X n ω) atTop (𝓝 (∫ ω, X 0 ω ∂μ)) :=
  strong_law_ae_real X hi (fun _ _ h => g.independent trivial trivial h)
    (fun i => g.sameLaw i trivial)

variable (g : Groups X μ (Set.Iio N))
include g

theorem unbiased (hN : 0 < N) (hi : Integrable (X 0) μ) :
    (∫ ω, empirical X N ω ∂μ) = ∫ ω, X 0 ω ∂μ := by
  have h : (N : ℝ) ≠ 0 := by positivity
  unfold empirical
  rw [integral_div, integral_finset_sum _ (fun i hi' =>
    (g.sameLaw i (mem_range.mp hi')).integrable_iff.mpr hi)]
  rw [sum_congr rfl (fun i hi' => (g.sameLaw i (mem_range.mp hi')).integral_eq)]
  simp [h]

theorem empirical_memLp (h₂ : MemLp (X 0) 2 μ) :
    MemLp (empirical X N) 2 μ := by
  have hs := memLp_finset_sum (range N)
    (fun i hi => (g.sameLaw i (mem_range.mp hi)).memLp_iff.mpr h₂)
  unfold empirical
  simpa only [div_eq_inv_mul] using hs.const_mul (N : ℝ)⁻¹

/-- Pairwise independence divides the variance of one group loss by N. -/
theorem variance_empirical (hN : 0 < N) (h₂ : MemLp (X 0) 2 μ) :
    variance (empirical X N) μ = variance (X 0) μ / N := by
  have hs := IndepFun.variance_sum (X := X) (s := range N)
    (fun i hi => (g.sameLaw i (mem_range.mp hi)).memLp_iff.mpr h₂)
    (fun _ hi _ hj hij => g.independent (mem_range.mp hi) (mem_range.mp hj) hij)
  have he : empirical X N = fun ω => (N : ℝ)⁻¹ * (∑ i ∈ range N, X i) ω := by
    ext ω
    simp only [empirical, sum_apply, div_eq_inv_mul]
  rw [he, variance_mul, hs]
  rw [sum_congr rfl (fun i hi => (g.sameLaw i (mem_range.mp hi)).variance_eq)]
  rw [sum_const, card_range, nsmul_eq_mul]
  have : (N : ℝ) ≠ 0 := by positivity
  field_simp

variable [IsProbabilityMeasure μ]

/-- The exact bias–variance identity of Appendix C.3. -/
theorem bias_variance (hN : 0 < N) (h₂ : MemLp (X 0) 2 μ) (L : ℝ) :
    (∫ ω, (empirical X N ω - L) ^ 2 ∂μ) =
      ((∫ ω, X 0 ω ∂μ) - L) ^ 2 + variance (X 0) μ / N := by
  have hm := g.empirical_memLp h₂
  have he : MemLp (fun ω => empirical X N ω - L) 2 μ := hm.sub (memLp_const L)
  have hv := variance_eq_sub he
  rw [variance_sub_const hm.aestronglyMeasurable, g.variance_empirical hN h₂,
    integral_sub (hm.integrable (by norm_num)) (integrable_const L),
    g.unbiased hN (h₂.integrable (by norm_num))] at hv
  simp [Measure.real] at hv
  linarith

/-- A root-mean-square bound with separate bias and sampling constants. -/
theorem rms_le (hN : 0 < N) (h₂ : MemLp (X 0) 2 μ) {L b V : ℝ}
    (hb : |(∫ ω, X 0 ω ∂μ) - L| ≤ b) (hv : variance (X 0) μ ≤ V) :
    √(∫ ω, (empirical X N ω - L) ^ 2 ∂μ) ≤ b + √V / √(N : ℝ) := by
  have hb₀ := (abs_nonneg _).trans hb
  have hV := (variance_nonneg _ _).trans hv
  rw [g.bias_variance hN h₂, ← sqrt_div hV]
  refine sqrt_le_iff.mpr ⟨by positivity, ?_⟩
  have hs := pow_le_pow_left₀ (abs_nonneg _) hb 2
  rw [sq_abs] at hs
  have hv' := div_le_div_of_nonneg_right hv (Nat.cast_nonneg (α := ℝ) N)
  nlinarith [sq_sqrt (by positivity : 0 ≤ V / (N : ℝ)),
    mul_nonneg hb₀ (sqrt_nonneg (V / (N : ℝ)))]

end Groups
end DIOL
