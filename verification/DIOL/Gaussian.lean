import DIOL.Parameters
import Mathlib.Probability.Distributions.Gaussian.Fernique
import Mathlib.Tactic.Module

/-!
# Gaussian rotations and the law of a pair

Write an input as m + u with u ∼ γ. In the product space of (u, v), rotation
produces the input and its independent tangent in one step. A second use of this
invariance identifies the joint law of the two endpoints.
-/

noncomputable section

open Real MeasureTheory ProbabilityTheory ContinuousLinearMap

namespace DIOL

variable {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]

/-- The curve of Remark 3.2 in centered coordinates. -/
def η (m : X) (s : ℝ) (z : X × X) : X := m + (rotation s z).1

/-- The pair with the smaller angle first. -/
def endpoints (m : X) (t : ℝ) (z : X × X) : X × X := (η m (-α t) z, η m (α t) z)

/-- The actual centered finite difference of the operator. -/
def centeredFD {Y : Type*} [NormedAddCommGroup Y] [NormedSpace ℝ Y]
    (G : X → Y) (m : X) (t : ℝ) (z : X × X) : Y :=
  (h t)⁻¹ • (G (endpoints m t z).2 - G (endpoints m t z).1)

theorem endpoints_eq (m : X) {t : ℝ} (ht : 0 < t) (z : X × X) :
    endpoints m t z =
      (m + q t • z.1 - (h t / 2) • z.2, m + q t • z.1 + (h t / 2) • z.2) := by
  simp only [endpoints, η, rotation_apply, cos_neg, sin_neg, cos_α ht, sin_α ht]
  congr 1 <;> module

/-- Recover the rescaled midpoint and normalized difference in the algorithm. -/
def recover (m : X) (t : ℝ) (p : X × X) : X × X :=
  (m + (q t)⁻¹ • ((2 : ℝ)⁻¹ • (p.1 + p.2) - m), (h t)⁻¹ • (p.2 - p.1))

theorem recover_endpoints (m : X) {t : ℝ} (ht : 0 < t) (z : X × X) :
    recover m t (endpoints m t z) = (m + z.1, z.2) := by
  rw [endpoints_eq m ht]
  have hq := (q_pos t).ne'
  have hh := (h_pos ht).ne'
  unfold recover
  simp only
  congr 1
  · congr 1
    rw [show (2 : ℝ)⁻¹ • (m + q t • z.1 - (h t / 2) • z.2 +
        (m + q t • z.1 + (h t / 2) • z.2)) - m = q t • z.1 by module]
    exact inv_smul_smul₀ hq _
  · rw [show m + q t • z.1 + (h t / 2) • z.2 -
        (m + q t • z.1 - (h t / 2) • z.2) = h t • z.2 by module]
    exact inv_smul_smul₀ hh _

theorem η_add (m : X) (s u : ℝ) (z : X × X) :
    η m (s + u) z = η m u (rotation s z) := by
  simp only [η, rotation_apply, cos_add, sin_add]
  module

variable [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
variable {γ : Measure X} [IsGaussian γ] (hγ : ∫ u, id u ∂γ = 0)
include hγ

/-- The two rotated coordinates are again independent with law γ. -/
theorem rotation_preserving (s : ℝ) :
    MeasurePreserving (rotation s) (γ.prod γ) (γ.prod γ) :=
  ⟨(rotation s).continuous.measurable, IsGaussian.map_rotation_eq_self hγ s⟩

/-- Every point of the curve has the original input distribution. -/
theorem η_law (m : X) (s : ℝ) :
    MeasurePreserving (η m s) (γ.prod γ) (γ.map (m + ·)) := by
  have hm : MeasurePreserving (m + ·) γ (γ.map (m + ·)) :=
    ⟨by fun_prop, rfl⟩
  exact hm.comp (measurePreserving_fst.comp (rotation_preserving hγ s))

/-- Shifting both angles leaves the joint law unchanged. -/
theorem pair_law (m : X) (s u : ℝ) :
    (γ.prod γ).map (fun z => (η m s z, η m (s + u) z)) =
      (γ.prod γ).map (fun z => (m + z.1, η m u z)) := by
  let pair := fun z : X × X => (m + z.1, η m u z)
  have hm : Measurable pair := by unfold pair η; fun_prop
  have hp : MeasurePreserving pair (γ.prod γ) ((γ.prod γ).map pair) := ⟨hm, rfl⟩
  simp_rw [η_add m s u]
  exact (hp.comp (rotation_preserving hγ s)).map_eq

/-- The paired endpoints have the law of an input and its OU transition over 2t. -/
theorem endpoints_law (m : X) {t : ℝ} (ht : 0 < t) :
    (γ.prod γ).map (endpoints m t) =
      (γ.prod γ).map (fun z => (m + z.1, m + (a t • z.1 + √(1 - a t ^ 2) • z.2))) := by
  have hs : sin (2 * α t) = √(1 - a t ^ 2) := by
    rw [← cos_two_α ht, ← abs_sin_eq_sqrt_one_sub_cos_sq, abs_of_nonneg]
    rw [sin_two_mul, sin_α ht, cos_α ht]
    have := h_pos ht
    have := q_pos t
    positivity
  have hp := pair_law hγ m (-α t) (2 * α t)
  rw [show -α t + 2 * α t = α t by ring] at hp
  simpa only [endpoints, η, rotation_apply, cos_two_α ht, hs] using hp

omit [CompleteSpace X] hγ in
/-- The input recovered from the pair is independent of the direction. -/
theorem recovered_law (m : X) {t : ℝ} (ht : 0 < t) :
    MeasurePreserving (fun z => recover m t (endpoints m t z)) (γ.prod γ)
      ((γ.map (m + ·)).prod γ) := by
  simp_rw [recover_endpoints m ht]
  have hm : MeasurePreserving (m + ·) γ (γ.map (m + ·)) := ⟨by fun_prop, rfl⟩
  exact hm.prod (MeasurePreserving.id γ)

end DIOL
