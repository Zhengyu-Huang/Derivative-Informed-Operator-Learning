import Mathlib.Analysis.InnerProductSpace.l2Space

/-!
# Reconstruction of a Hilbert–Schmidt operator from its columns

For a Hilbert basis e, a square-summable family of columns v acts on u by
summing the vectors v j weighted by the coordinates of u in e. Cauchy–Schwarz
gives absolute convergence and bounds the operator norm by the column norm.
-/

noncomputable section

open scoped ENNReal

namespace DIOL

variable {H Y κ : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] [CompleteSpace Y]
  (e : HilbertBasis κ ℝ H) (v : lp (fun _ : κ => Y) 2)

omit [CompleteSpace Y] in
private theorem column_bound (u : H) :
    Summable (fun j => ‖e.repr u j • v j‖) ∧
      ∑' j, ‖e.repr u j • v j‖ ≤ ‖v‖ * ‖u‖ := by
  have hp : (2 : ℝ≥0∞).toReal.HolderConjugate (2 : ℝ≥0∞).toReal := by
    rw [Real.holderConjugate_iff]
    norm_num
  obtain ⟨C, _, hc, hs⟩ := Real.inner_le_Lp_mul_Lq_hasSum_of_nonneg hp
    (norm_nonneg (e.repr u)) (norm_nonneg v)
    (fun j => norm_nonneg (e.repr u j)) (fun j => norm_nonneg (v j))
    (lp.hasSum_norm hp.pos (e.repr u)) (lp.hasSum_norm hp.pos v)
  simp only [norm_smul]
  exact ⟨hs.summable, hs.tsum_eq.trans_le (by simpa [mul_comm] using hc)⟩

private def columnLinear : H →ₗ[ℝ] Y where
  toFun u := ∑' j, e.repr u j • v j
  map_add' u w := by
    simp only [map_add, lp.coeFn_add, Pi.add_apply, add_smul]
    exact (column_bound e v u).1.of_norm.tsum_add (column_bound e v w).1.of_norm
  map_smul' a u := by
    simp only [map_smul, lp.coeFn_smul, Pi.smul_apply, smul_assoc, RingHom.id_apply]
    exact (column_bound e v u).1.of_norm.tsum_const_smul a

/-- The bounded operator whose columns in the basis e are v. -/
def columnOperator : H →L[ℝ] Y :=
  (columnLinear e v).mkContinuous ‖v‖ fun u =>
    (norm_tsum_le_tsum_norm (column_bound e v u).1).trans (column_bound e v u).2

/-- The reconstruction takes each basis vector to its prescribed column. -/
@[simp] theorem columnOperator_apply_basis (j : κ) : columnOperator e v (e j) = v j := by
  classical
  change (∑' i, e.repr (e j) i • v i) = v j
  rw [e.repr_self, tsum_eq_single j, lp.single_apply_self, one_smul]
  intro i hi
  rw [lp.single_apply_ne _ _ _ hi, zero_smul]

/-- The columns uniquely determine a bounded operator on all of H. -/
theorem columnOperator_unique {A : H →L[ℝ] Y} (hA : ∀ j, A (e j) = v j) :
    A = columnOperator e v := by
  ext u
  have hs := A.hasSum (e.hasSum_repr u)
  simp only [map_smul, hA] at hs
  exact hs.tsum_eq.symm

/-- The squared Hilbert–Schmidt norm is the squared ℓ² norm of the column family. -/
theorem columnOperator_hasSum :
    HasSum (fun j => ‖columnOperator e v (e j)‖ ^ 2) (‖v‖ ^ 2) := by
  simp only [columnOperator_apply_basis]
  simpa using lp.hasSum_norm (by norm_num : (0 : ℝ) < (2 : ℝ≥0∞).toReal) v

/-- Every square-summable family represents exactly one Hilbert–Schmidt operator. -/
theorem existsUnique_columnOperator :
    ∃! A : H →L[ℝ] Y, (∀ j, A (e j) = v j) ∧ HasSum (fun j => ‖A (e j)‖ ^ 2) (‖v‖ ^ 2) :=
  ⟨columnOperator e v, ⟨columnOperator_apply_basis e v, columnOperator_hasSum e v⟩,
    fun _ hA => columnOperator_unique e v hA.1⟩

end DIOL
