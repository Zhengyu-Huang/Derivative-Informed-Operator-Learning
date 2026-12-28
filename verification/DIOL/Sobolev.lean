import DIOL.Approximation
import DIOL.Directional
import DIOL.RotationTest
import DIOL.Smooth

/-!
# Weak directional derivatives by approximation

The smooth class is specified by the properties of its representatives used
in the proof. The operator and derivative field are bounded and continuous.
The classical derivative is uniformly bounded, and its response in a Gaussian
direction represents the derivative field under the same isometry J for every
approximant. No differentiability of the limiting operator is required.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology Real
open scoped RealInnerProductSpace

namespace DIOL

variable {X Y V : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  [NormedAddCommGroup V] [InnerProductSpace ℝ V]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)
  {J : V →ₗᵢ[ℝ] Lp Y 2 γ} {F G : Lp Y 2 (γ.map (m + ·))}
  {T U : Lp V 2 (γ.map (m + ·))} {S D : Lp Y 2 (γ.prod γ)}

include hγ in
theorem Represents.pairing (hS : Represents m J T S) (hD : Represents m J U D) :
    ⟪S, D⟫ = ⟪T, U⟫ := by
  have h := hS.inner hγ m hD 0
  rwa [LinearIsometry.inner_map_map, cos_zero, correlation_one] at h

include hγ in
theorem Represents.distance (hS : Represents m J T S) (hD : Represents m J U D) :
    ‖S - D‖ = ‖T - U‖ := by
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [norm_sub_sq_real, norm_sub_sq_real, hS.pairing hγ m hD, hS.norm hγ m, hD.norm hγ m]

/-- Smooth data for the operator G, its derivative field U and its response D. -/
structure SmoothData (J : V →ₗᵢ[ℝ] Lp Y 2 γ) (G : Lp Y 2 (γ.map (m + ·)))
    (U : Lp V 2 (γ.map (m + ·))) (D : Lp Y 2 (γ.prod γ)) : Prop where
  represents : Represents m J U D
  operator : ∃ (g : X → Y) (A : X → X →L[ℝ] Y) (C : ℝ), G =ᵐ[γ.map (m + ·)] g ∧
    D =ᵐ[γ.prod γ] (fun z => A (m + z.1) z.2) ∧ (∀ x, HasFDerivAt g (A x) x) ∧
    (∀ x, ‖g x‖ ≤ C) ∧ (∀ x, ‖A x‖ ≤ C)
  field : ∃ (u : X → V) (C : ℝ), U =ᵐ[γ.map (m + ·)] u ∧ Continuous u ∧ ∀ x, ‖u x‖ ≤ C

theorem SmoothData.derivative (p : SmoothData m J G U D) :
    HasDerivAt (output hγ m G) D 0 := by
  obtain ⟨_, _, _, hg, hd, ha, _, hb⟩ := p.operator
  exact output_derivative hγ m hg hd ha hb

theorem SmoothData.test (p : SmoothData m J F T S) (r : SmoothData m J G U D) (s : ℝ) :
    ⟪S, output hγ m G s⟫ = sin s * correlation hγ m T U (cos s) := by
  obtain ⟨_, A, _, _, hS, _⟩ := p.operator
  rw [gaussian_linear_test hγ m A hS (r.derivative hγ m), p.represents.inner hγ m r.represents]

theorem SmoothData.step (p : SmoothData m J F T S) (r : SmoothData m J G U D) :
    CorrelationStep (correlation hγ m F G) (correlation hγ m T U) := by
  obtain ⟨_, _, _, hg, _, ha, hb, _⟩ := r.operator
  obtain ⟨_, _, hu, hc, hC⟩ := r.field
  have hg' := continuous_output hγ m hg (continuous_iff_continuousAt.mpr
    (fun x => (ha x).continuousAt)) hb
  have hu' : Continuous (correlation hγ m T U) :=
    continuous_const.inner ((continuous_output hγ m hu hc hC).comp continuous_arccos)
  exact correlationStep_of_rotation (output_hasCorrelation hγ m G F) (p.derivative hγ m)
    hg' (p.test hγ m r) hu'.continuousOn

/-- Closure of the smooth data in the three mean-square spaces. -/
def WeakDerivative (J : V →ₗᵢ[ℝ] Lp Y 2 γ) (G : Lp Y 2 (γ.map (m + ·)))
    (U : Lp V 2 (γ.map (m + ·))) (D : Lp Y 2 (γ.prod γ)) : Prop :=
  ∃ Gₙ Uₙ Dₙ, Tendsto Gₙ atTop (𝓝 G) ∧ Tendsto Uₙ atTop (𝓝 U) ∧
    Tendsto Dₙ atTop (𝓝 D) ∧ ∀ n : ℕ, SmoothData m J (Gₙ n) (Uₙ n) (Dₙ n)

include hγ in
/-- For Gaussian inputs, convergence of the operators and derivative fields
suffices to construct the weak directional derivative. -/
theorem exists_directional [CompleteSpace Y]
    {Gₙ : ℕ → Lp Y 2 (γ.map (m + ·))} {Uₙ : ℕ → Lp V 2 (γ.map (m + ·))}
    (hG : Tendsto Gₙ atTop (𝓝 G)) (hU : Tendsto Uₙ atTop (𝓝 U))
    (h : ∀ n, ∃ d, SmoothData m J (Gₙ n) (Uₙ n) d) :
    ∃ D, WeakDerivative m J G U D := by
  choose Dₙ hd using h
  obtain ⟨D, hD⟩ := directional_limit (Dₙ := Dₙ) hU fun n k =>
    (hd n).represents.distance hγ m (hd k).represents
  exact ⟨D, Gₙ, Uₙ, Dₙ, hG, hU, hD, hd⟩

namespace WeakDerivative

variable (p : WeakDerivative m J F T S) (r : WeakDerivative m J G U D)

include hγ p r in
theorem pairing : ⟪S, D⟫ = ⟪T, U⟫ := by
  obtain ⟨_, _, _, _, hT, hS, hp⟩ := p
  obtain ⟨_, _, _, _, hU, hD, hr⟩ := r
  exact tendsto_nhds_unique (hS.inner hD) ((hT.inner hU).congr'
    (Eventually.of_forall fun n => ((hp n).represents.pairing hγ m (hr n).represents).symm))

include p r in
theorem test (s : ℝ) : ⟪S, output hγ m G s⟫ = sin s * correlation hγ m T U (cos s) := by
  obtain ⟨_, _, _, _, hT, hS, hp⟩ := p
  obtain ⟨Gₙ, _, _, hG, hU, _, hr⟩ := r
  have hz : Tendsto (fun n => output hγ m (Gₙ n) s) atTop (𝓝 (output hγ m G s)) :=
    ((Lp.compMeasurePreservingₗᵢ ℝ _ (η_law hγ m s)).continuous.tendsto _).comp hG
  exact tendsto_nhds_unique (hS.inner hz)
    (((tendsto_const_nhds (x := sin s)).mul
      ((correlation_uniform hγ m hT hU).tendsto_at (cos s))).congr'
        (Eventually.of_forall fun n => ((hp n).test hγ m (hr n) s).symm))

include p r in
/-- Equation (B.4) follows by applying CorrelationStep.integral. -/
theorem step : CorrelationStep (correlation hγ m F G) (correlation hγ m T U) := by
  obtain ⟨_, _, _, hF, hT, _, hp⟩ := p
  obtain ⟨_, _, _, hG, hU, _, hr⟩ := r
  exact CorrelationStep.of_uniform_limit (correlation_uniform hγ m hF hG)
    (correlation_uniform hγ m hT hU) (fun n => (hp n).step hγ m (hr n))

include r in
/-- First-order data for the stability and convergence estimates of Lemma 3.1. -/
theorem firstOrder :
    FirstOrder (output hγ m G) D (correlation hγ m G G) (correlation hγ m U U) :=
  ⟨output_hasCorrelation hγ m G G, r.step hγ m r, r.test hγ m r,
    by rw [correlation_one, ← real_inner_self_eq_norm_sq, r.pairing hγ m r],
    (output_hasCorrelation hγ m U U).maxAtOne⟩

include hγ r in
/-- Both limits are independent of the approximating sequence. -/
theorem unique (r' : WeakDerivative m J G T S) : D = S ∧ U = T := by
  have hd := tendsto_nhds_unique (r.firstOrder hγ m).convergence (r'.firstOrder hγ m).convergence
  refine ⟨hd, sub_eq_zero.mp (norm_eq_zero.mp ?_)⟩
  have h := congrArg (fun x => ‖x - S‖ ^ 2) hd
  simp only [sub_self, norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow] at h
  apply sq_eq_zero_iff.mp
  rw [norm_sub_sq_real, ← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq,
    ← r.pairing hγ m r, ← r'.pairing hγ m r', ← r.pairing hγ m r',
    real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, ← norm_sub_sq_real, h]

end WeakDerivative

end DIOL
