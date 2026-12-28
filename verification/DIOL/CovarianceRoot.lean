import DIOL.SquareRoot

/-!
# Existence of the covariance square root

To obtain the range description in Section 2.1 directly from the Gaussian
law, write C = ιι* and choose c > ‖ι‖². Then T = 1 − C/c is a self-adjoint
contraction. Starting at zero, the iteration B ↦ (T + B²)/2 converges in
operator norm. Its limit gives the positive square root √c (1 − B).
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology ContinuousLinearMap Real
open scoped RealInnerProductSpace

namespace DIOL

variable {X : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]

/-- Scalar majorant for the iteration and its increments. -/
private def majorant : ℕ → ℝ
  | 0 => 0
  | n + 1 => (1 + majorant n ^ 2) / 2

private theorem majorant_mono : Monotone majorant := by
  apply monotone_nat_of_le_succ
  intro n
  rw [majorant]
  nlinarith [sq_nonneg (1 - majorant n)]

private theorem majorant_le (n : ℕ) : majorant n ≤ 1 := by
  induction n with
  | zero => simp [majorant]
  | succ n ih =>
    have h : 0 ≤ majorant n := majorant_mono (Nat.zero_le n)
    rw [majorant]
    nlinarith

private def iterateRoot (T : X →L[ℝ] X) : ℕ → X →L[ℝ] X
  | 0 => 0
  | n + 1 => (1 / 2 : ℝ) • (T + iterateRoot T n ^ 2)

private theorem iterateRoot_bound {T : X →L[ℝ] X} (ht : ‖T‖ ≤ 1) (n : ℕ) :
    ‖iterateRoot T n‖ ≤ majorant n := by
  induction n with
  | zero => simp [iterateRoot, majorant]
  | succ n ih =>
    rw [iterateRoot, majorant, norm_smul, Real.norm_of_nonneg (by norm_num : (0 : ℝ) ≤ 1/2)]
    have hs : ‖iterateRoot T n ^ 2‖ ≤ majorant n ^ 2 := by
      rw [sq, sq]
      exact (norm_mul_le _ _).trans (mul_self_le_mul_self (norm_nonneg _) ih)
    linarith [norm_add_le T (iterateRoot T n ^ 2)]

private theorem iterateRoot_dist {T : X →L[ℝ] X} (ht : ‖T‖ ≤ 1) (i j : ℕ) (hij : i ≤ j) :
    ‖iterateRoot T j - iterateRoot T i‖ ≤ majorant j - majorant i := by
  induction i generalizing j with
  | zero => simpa [iterateRoot, majorant] using iterateRoot_bound ht j
  | succ i ih =>
    obtain _ | j := j
    · omega
    have h := ih j (by omega)
    let A := iterateRoot T j
    let B := iterateRoot T i
    have h₁ := (norm_mul_le A (A - B)).trans
      (mul_le_mul (iterateRoot_bound ht j) h (norm_nonneg _) ((norm_nonneg _).trans
        (iterateRoot_bound ht j)))
    have h₂ := (norm_mul_le (A - B) B).trans
      (mul_le_mul h (iterateRoot_bound ht i) (norm_nonneg _) ((norm_nonneg _).trans h))
    have he : A ^ 2 - B ^ 2 = A * (A - B) + (A - B) * B := by
      rw [sq, sq, mul_sub, sub_mul]
      abel
    rw [iterateRoot, iterateRoot, ← smul_sub, add_sub_add_left_eq_sub, norm_smul,
      Real.norm_of_nonneg (by norm_num : (0 : ℝ) ≤ 1/2), majorant, majorant]
    change 1 / 2 * ‖A ^ 2 - B ^ 2‖ ≤ _
    rw [he]
    linarith [norm_add_le (A * (A - B)) ((A - B) * B)]

variable [CompleteSpace X]

private theorem contraction_root {T : X →L[ℝ] X} (hs : IsSelfAdjoint T) (ht : ‖T‖ ≤ 1) :
    ∃ B : X →L[ℝ] X, IsSelfAdjoint B ∧ ‖B‖ ≤ 1 ∧ B = (1 / 2 : ℝ) • (T + B ^ 2) := by
  have hb : BddAbove (Set.range majorant) := ⟨1, by rintro _ ⟨n, rfl⟩; exact majorant_le n⟩
  have hc := (tendsto_atTop_ciSup majorant_mono hb).cauchySeq
  have hd (i j : ℕ) (hij : i ≤ j) :
      dist (iterateRoot T j) (iterateRoot T i) ≤ dist (majorant j) (majorant i) := by
    rw [dist_eq_norm, Real.dist_eq]
    exact (iterateRoot_dist ht i j hij).trans (le_abs_self _)
  have hC : CauchySeq (iterateRoot T) := by
    apply Metric.cauchySeq_iff.mpr
    intro ε hε
    obtain ⟨n, hn⟩ := Metric.cauchySeq_iff.mp hc ε hε
    refine ⟨n, fun i hi j hj => ?_⟩
    rcases le_total i j with hij | hji
    · rw [dist_comm]
      exact (hd i j hij).trans_lt (hn j hj i hi)
    exact (hd j i hji).trans_lt (hn i hi j hj)
  obtain ⟨B, hB⟩ := cauchySeq_tendsto_of_complete hC
  refine ⟨B, ?_,
    le_of_tendsto' hB.norm (fun n => (iterateRoot_bound ht n).trans (majorant_le n)), ?_⟩
  · have h (n : ℕ) : IsSelfAdjoint (iterateRoot T n) := by
      induction n with
      | zero => simp [iterateRoot]
      | succ n ih => exact IsSelfAdjoint.smul (by simp [IsSelfAdjoint]) (hs.add (ih.pow 2))
    exact tendsto_nhds_unique hB.star (hB.congr (fun n => (h n).star_eq.symm))
  · exact tendsto_nhds_unique ((tendsto_add_atTop_iff_nat 1).mpr hB)
      (tendsto_const_nhds.smul (tendsto_const_nhds.add (hB.pow 2)))

/-- The square root is constructed on the original real Hilbert space.
The normalization also covers the zero covariance. -/
private theorem positive_root {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [CompleteSpace H] (A : H →L[ℝ] X) :
    ∃ S : X →L[ℝ] X, IsSelfAdjoint S ∧ (∀ x, 0 ≤ ⟪x, S x⟫) ∧
      ∀ x, S (S x) = A (adjoint A x) := by
  let c := ‖A‖ ^ 2 + 1
  have hc : 0 < c := by unfold c; positivity
  let C := A.comp (adjoint A)
  let T := (1 : X →L[ℝ] X) - c⁻¹ • C
  have hs : IsSelfAdjoint T := by
    have h : IsSelfAdjoint C := by
      unfold C
      rw [isSelfAdjoint_iff', adjoint_comp, adjoint_adjoint]
    exact (show IsSelfAdjoint (1 : X →L[ℝ] X) from star_one _).sub
      (IsSelfAdjoint.smul (by simp [IsSelfAdjoint]) h)
  have ht : ‖T‖ ≤ 1 := by
    apply opNorm_le_bound _ zero_le_one
    intro x
    rw [one_mul]
    apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    change ‖x - c⁻¹ • A (adjoint A x)‖ ^ 2 ≤ _
    rw [norm_sub_sq_real, real_inner_smul_right, ← adjoint_inner_left,
      real_inner_self_eq_norm_sq, norm_smul, Real.norm_of_nonneg (by positivity : 0 ≤ c⁻¹)]
    have h₁ := pow_le_pow_left₀ (norm_nonneg _) (A.le_opNorm (adjoint A x)) 2
    rw [mul_pow] at h₁
    have h₂ : ‖A‖ ^ 2 * ‖adjoint A x‖ ^ 2 ≤ 2 * c * ‖adjoint A x‖ ^ 2 :=
      mul_le_mul_of_nonneg_right (by unfold c; nlinarith [sq_nonneg ‖A‖]) (sq_nonneg _)
    field_simp
    linarith
  obtain ⟨B, hb, hn, he⟩ := contraction_root hs ht
  let D := (1 : X →L[ℝ] X) - B
  have hd : D ^ 2 = c⁻¹ • C := by
    have h : (2 : ℝ) • B = T + B ^ 2 := by
      nth_rw 1 [he]
      rw [smul_smul, show (2 : ℝ) * (1 / 2) = 1 by norm_num, one_smul]
    rw [show D ^ 2 = 1 - (2 : ℝ) • B + B ^ 2 by
      simp only [D, sq, sub_mul, mul_sub, one_mul, mul_one, two_smul]
      abel, h]
    unfold T
    abel
  refine ⟨√c • D, IsSelfAdjoint.smul (by simp [IsSelfAdjoint])
    ((show IsSelfAdjoint (1 : X →L[ℝ] X) from star_one _).sub hb), ?_, ?_⟩
  · intro x
    change 0 ≤ ⟪x, √c • (x - B x)⟫
    rw [real_inner_smul_right, inner_sub_right, real_inner_self_eq_norm_sq]
    apply mul_nonneg (sqrt_nonneg _)
    apply sub_nonneg.mpr
    have h := (B.le_opNorm x).trans (mul_le_of_le_one_left (norm_nonneg _) hn)
    exact (le_abs_self _).trans ((abs_real_inner_le_norm _ _).trans
      (by rw [sq]; exact mul_le_mul_of_nonneg_left h (norm_nonneg _)))
  · intro x
    change √c • D (√c • D x) = C x
    rw [map_smul, smul_smul, mul_self_sqrt hc.le, ← mul_apply, ← sq, hd, smul_apply,
      smul_inv_smul₀ hc.ne']

variable [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] (γ : Measure X)
  [IsGaussian γ]

/-- A positive covariance square root and its Cameron–Martin inclusion.
For a centered law the covariance form is the second moment form. -/
theorem exists_covariance_root :
    ∃ S : X →L[ℝ] X, IsSelfAdjoint S ∧ (∀ x, 0 ≤ ⟪x, S x⟫) ∧
      (∀ x, (∫ v, ⟪x, v⟫ ^ 2 ∂γ) = ⟪x, S (S x)⟫) ∧
      FactorsCovariance γ (rootEmbedding S) := by
  obtain ⟨S, hs, hp, he⟩ := positive_root (embedding γ)
  have h (x : X) : (∫ v, ⟪x, v⟫ ^ 2 ∂γ) = ⟪x, S (S x)⟫ := by
    rw [he]
    exact embedding_covariance γ x
  exact ⟨S, hs, hp, h, rootEmbedding_covariance S γ hs h⟩

end DIOL
