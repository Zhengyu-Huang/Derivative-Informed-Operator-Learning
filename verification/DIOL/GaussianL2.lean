import DIOL.FiniteDifference
import DIOL.Gaussian
import Mathlib.MeasureTheory.Function.L2Space

/-!
# Square-integrable outputs at Gaussian inputs

The input distribution is the translate of γ by m. Pullback along each rotated
input is a linear isometry on L². All statements concern equivalence classes, so
the resulting finite differences are independent of the choice of representative.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Real ContinuousLinearMap
open scoped RealInnerProductSpace

namespace DIOL

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)

/-- The curve of outputs G(η(s)) in L² of two independent centered inputs. -/
def output (G : Lp Y 2 (γ.map (m + ·))) (s : ℝ) : Lp Y 2 (γ.prod γ) :=
  Lp.compMeasurePreserving (η m s) (η_law hγ m s) G

/-- The two-input correlation Bᵣ(F,G). -/
def correlation (F G : Lp Y 2 (γ.map (m + ·))) (r : ℝ) : ℝ :=
  ⟪output hγ m F 0, output hγ m G (arccos r)⟫

variable (G : Lp Y 2 (γ.map (m + ·)))

omit [InnerProductSpace ℝ Y] in
theorem output_ae (s : ℝ) : output hγ m G s =ᵐ[γ.prod γ] G ∘ η m s :=
  Lp.coeFn_compMeasurePreserving G (η_law hγ m s)

omit [InnerProductSpace ℝ Y] in
theorem output_norm (s : ℝ) : ‖output hγ m G s‖ = ‖G‖ :=
  Lp.norm_compMeasurePreserving G (η_law hγ m s)

/-- Identify the abstract vector Q with the actual difference of evaluations. -/
theorem Q_output_ae (t : ℝ) :
    (fun z => Q (output hγ m G) t z) =ᵐ[γ.prod γ] centeredFD G m t := by
  let Z := output hγ m G
  filter_upwards [Lp.coeFn_smul (h t)⁻¹ (Z (α t) - Z (-α t)),
    Lp.coeFn_sub (Z (α t)) (Z (-α t)), output_ae hγ m G (α t),
    output_ae hγ m G (-α t)] with z hsm hsub hp hn
  exact hsm.trans (congrArg ((h t)⁻¹ • ·) (hsub.trans (congrArg₂ (· - ·) hp hn)))

include hγ in
theorem neg_preserving : MeasurePreserving (fun x : X => -x) γ γ := by
  have hf : MeasurePreserving Prod.fst (γ.prod γ) γ := measurePreserving_fst
  have hp := (hf.comp (rotation_preserving hγ π)).map_eq
  have he : (Prod.fst ∘ (rotation π : X × X →L[ℝ] X × X)) = (fun x : X => -x) ∘ Prod.fst := by
    ext
    simp [rotation_apply]
  rw [he, ← Measure.map_map (by fun_prop) hf.measurable, hf.map_eq] at hp
  exact ⟨by fun_prop, hp⟩

include hγ in
/-- Use the sign of the angle to choose between a rotation and a reflection. -/
private theorem align (s u : ℝ) :
    ∃ T : X × X → X × X, MeasurePreserving T (γ.prod γ) (γ.prod γ) ∧
      (∀ z, η m 0 (T z) = η m s z) ∧
      (∀ z, η m (arccos (cos (u - s))) (T z) = η m u z) := by
  have hc := cos_arccos (neg_one_le_cos (u - s)) (cos_le_one (u - s))
  have hs : sin (arccos (cos (u - s))) = |sin (u - s)| := by
    rw [sin_arccos, abs_sin_eq_sqrt_one_sub_cos_sq]
  have shift (z : X × X) : η m u z = η m (u - s) (rotation s z) := by
    rw [← η_add, add_sub_cancel]
  by_cases hpos : 0 ≤ sin (u - s)
  · refine ⟨rotation s, rotation_preserving hγ s, ?_, ?_⟩
    · intro z
      simp [η, rotation_apply]
    · intro z
      rw [shift]
      simp only [η, rotation_apply, hc, hs, abs_of_nonneg hpos]
  · let R := Prod.map (id : X → X) (fun x : X => -x)
    refine ⟨R ∘ rotation s, ((MeasurePreserving.id γ).prod
      (neg_preserving hγ)).comp (rotation_preserving hγ s), ?_, ?_⟩
    · intro z
      simp [R, η, rotation_apply]
    · intro z
      rw [shift]
      simp [R, η, rotation_apply, hc, hs, abs_of_neg (lt_of_not_ge hpos)]
      exact add_comm _ _

private theorem pullback_output (T : X × X → X × X)
    (hT : MeasurePreserving T (γ.prod γ) (γ.prod γ)) (s u : ℝ)
    (he : ∀ z, η m s (T z) = η m u z) :
    Lp.compMeasurePreservingₗᵢ ℝ T hT (output hγ m G s) = output hγ m G u := by
  apply Lp.ext
  filter_upwards [Lp.coeFn_compMeasurePreserving (output hγ m G s) hT,
    hT.quasiMeasurePreserving.ae (output_ae hγ m G s), output_ae hγ m G u] with z h₁ h₂ h₃
  exact h₁.trans (h₂.trans ((congrArg G (he z)).trans h₃.symm))

/-- Stationarity of the output correlations for arbitrary L² operators. -/
theorem output_hasCorrelation (F : Lp Y 2 (γ.map (m + ·))) :
    HasCorrelation (output hγ m F) (output hγ m G) (correlation hγ m F G) := by
  intro s u
  obtain ⟨T, hT, h₁, h₂⟩ := align hγ m s u
  unfold correlation
  rw [← pullback_output hγ m F T hT 0 s h₁,
    ← pullback_output hγ m G T hT _ u h₂, LinearIsometry.inner_map_map]

end DIOL
