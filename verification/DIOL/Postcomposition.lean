import DIOL.SobolevGraph

/-!
# Changes of output coordinates for weak derivatives

A bounded linear map of the output commutes with differentiation on the
cylindrical class. Passing to the graph closure gives the same rule for
weak derivatives. In particular, the two coordinate maps in Appendix A.3
can be applied at each step of the recursive Sobolev definition.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology

namespace DIOL

variable {X Y V : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  [NormedAddCommGroup V] [InnerProductSpace ℝ V]

theorem Cylindrical.postcomp {g : X → Y} (hg : Cylindrical g) (L : Y →L[ℝ] V) :
    Cylindrical (L ∘ g) := by
  induction hg with
  | zero => simpa [Function.comp_def] using (zero (X := X) (Y := V))
  | term h R w => simpa only [Function.comp_def, map_smul] using term h R (L w)
  | add _ _ ih ik => simpa only [Function.comp_def, map_add] using ih.add ik

variable [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  {γ : Measure X} [IsGaussian γ] (m : X)

theorem response_postcomp (L : Y →L[ℝ] V) (A : X →L[ℝ] Y) :
    response γ (L.comp A) = L.compLpL 2 γ (response γ A) := by
  apply Lp.ext
  filter_upwards [response_ae γ (L.comp A), L.coeFn_compLpL (response γ A),
    response_ae γ A] with v h₁ h₂ h₃
  rw [h₁, h₂, h₃]
  rfl

/-- A bounded linear map on the output commutes with weak differentiation. -/
theorem HasGradient.postcomp {G : Lp Y 2 (γ.map (m + ·))}
    {U : Lp (Lp Y 2 γ) 2 (γ.map (m + ·))} (p : HasGradient m G U) (L : Y →L[ℝ] V) :
    HasGradient m (L.compLpL 2 (γ.map (m + ·)) G)
      ((L.compLpL 2 γ).compLpL 2 (γ.map (m + ·)) U) := by
  obtain ⟨Gₙ, Uₙ, hG, hU, h⟩ := (hasGradient_iff m).mp p
  refine (hasGradient_iff m).mpr ⟨_, _, ((L.compLpL 2 _).continuous.tendsto _).comp hG,
    (((L.compLpL 2 γ).compLpL 2 _).continuous.tendsto _).comp hU, fun n => ?_⟩
  obtain ⟨g, hg, h₁, h₂⟩ := h n
  refine ⟨L ∘ g, hg.postcomp L, ?_, ?_⟩
  · filter_upwards [L.coeFn_compLpL (Gₙ n), h₁] with x hx he
    exact hx.trans (congrArg L he)
  · filter_upwards [(L.compLpL 2 γ).coeFn_compLpL (Uₙ n), h₂] with x hx he
    refine hx.trans ((congrArg (L.compLpL 2 γ) he).trans ?_)
    rw [Function.comp_apply, Function.comp_apply, (L.hasFDerivAt.comp x (hg.regular.1 x)).fderiv,
      response_postcomp]

/-- Two fields are related by linear contractions on the output spaces
which are inverse to one another on these fields. -/
def FieldsCorrespond {ρ : Measure X} (B : Lp Y 2 ρ) (U : Lp V 2 ρ) : Prop :=
  ∃ (R : Y →L[ℝ] V) (S : V →L[ℝ] Y), ‖R‖ ≤ 1 ∧ ‖S‖ ≤ 1 ∧
    R.compLpL 2 ρ B = U ∧ S.compLpL 2 ρ U = B

theorem FieldsCorrespond.norm_eq {Ω : Type*} [MeasurableSpace Ω] {ρ : Measure Ω}
    {B : Lp Y 2 ρ} {U : Lp V 2 ρ}
    (h : FieldsCorrespond B U) : ‖B‖ = ‖U‖ := by
  obtain ⟨R, S, hr, hs, hR, hS⟩ := h
  apply le_antisymm
  · rw [← hS]
    exact (S.norm_compLp_le U).trans (mul_le_of_le_one_left (norm_nonneg _) hs)
  · rw [← hR]
    exact (R.norm_compLp_le B).trans (mul_le_of_le_one_left (norm_nonneg _) hr)

variable {B : Lp Y 2 (γ.map (m + ·))} {U : Lp V 2 (γ.map (m + ·))}

/-- Either field may be used to test for one more weak derivative. -/
theorem FieldsCorrespond.domain_iff (h : FieldsCorrespond B U) :
    (∃ B₂, HasGradient m B B₂) ↔ ∃ U₂, HasGradient m U U₂ := by
  obtain ⟨R, S, _, _, hR, hS⟩ := h
  constructor
  · rintro ⟨_, p⟩
    exact ⟨_, hR ▸ p.postcomp m R⟩
  · rintro ⟨_, p⟩
    exact ⟨_, hS ▸ p.postcomp m S⟩

/-- The coordinate change can be iterated through each Sobolev order,
preserving the norm of every weak derivative. -/
theorem FieldsCorrespond.derivative [CompleteSpace Y] [CompleteSpace V]
    (hγ : ∫ x, id x ∂γ = 0) (h : FieldsCorrespond B U)
    {B₂ U₂} (p : HasGradient m B B₂) (r : HasGradient m U U₂) :
    FieldsCorrespond B₂ U₂ := by
  obtain ⟨R, S, hr, hs, hR, hS⟩ := h
  refine ⟨R.compLpL 2 γ, S.compLpL 2 γ, (R.norm_compLpL_le).trans hr,
    (S.norm_compLpL_le).trans hs, ?_, ?_⟩
  · have hp := p.postcomp m R
    rw [hR] at hp
    exact hp.unique m hγ r
  · have hu := r.postcomp m S
    rw [hS] at hu
    exact hu.unique m hγ p

end DIOL
