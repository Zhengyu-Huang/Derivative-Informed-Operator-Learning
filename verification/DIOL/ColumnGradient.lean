import DIOL.GaussianRepresentation
import DIOL.SobolevCoordinates
import DIOL.Training

/-!
# Weak derivatives in Hilbert–Schmidt columns

`ColumnGradient` specializes the two limits in Section 2.2 to Gaussian inputs.
The same pair of linear contractions converts every weak derivative between
columns and Gaussian responses. This gives uniqueness, equality of the derivative
errors in the Sobolev loss and the domain equivalences through order three.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology

namespace DIOL

variable {X H Y ι κ : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  {γ : Measure X} [IsGaussian γ] (m : X) [Countable ι]
  (b : HilbertBasis ι ℝ Y) (e : HilbertBasis κ ℝ H) (iota : H →L[ℝ] X)
  (hcov : ∀ L : X →L[ℝ] ℝ, HasSum (fun j => L (iota (e j)) ^ 2) (∫ v, L v ^ 2 ∂γ))

/-- The cylindrical approximants converge to `G` in mean square and the columns
of their derivatives along `iota` converge to `B` in mean square. -/
def ColumnGradient (G : Lp Y 2 (γ.map (m + ·)))
    (B : Lp (lp (fun _ : κ => Y) 2) 2 (γ.map (m + ·))) : Prop :=
  ∃ g, ColumnApproximation b e iota hcov g G B

namespace ColumnGradient

variable [CompleteSpace Y] {G F : Lp Y 2 (γ.map (m + ·))}
  {B C : Lp (lp (fun _ : κ => Y) 2) 2 (γ.map (m + ·))}
  {U T : Lp (Lp Y 2 γ) 2 (γ.map (m + ·))}

/-- The first-order Sobolev domains agree. -/
theorem exists_iff :
    (∃ B, ColumnGradient m b e iota hcov G B) ↔ ∃ U, HasGradient m G U := by
  rw [exists_hasGradient_iff_columns m b e iota hcov]
  constructor
  · rintro ⟨B, g, hg, hG, hB⟩
    exact ⟨g, hg, hG, B, hB⟩
  · rintro ⟨g, hg, hG, B, hB⟩
    exact ⟨B, g, hg, hG, hB⟩

section Fields

variable {m b e iota hcov} (hγ : ∫ v, id v ∂γ = 0)
include hγ

/-- Any fixed coordinate maps that work on bounded operators also work on
the limits of all cylindrical approximations. -/
theorem coordinates (p : ColumnGradient m b e iota hcov G B) (r : HasGradient m G U)
    {R : lp (fun _ : κ => Y) 2 →L[ℝ] Lp Y 2 γ}
    {S : Lp Y 2 γ →L[ℝ] lp (fun _ : κ => Y) 2}
    (hR : ∀ A, R (hsColumns b e iota γ hcov A) = response γ A)
    (hS : ∀ A, S (response γ A) = hsColumns b e iota γ hcov A) :
    R.compLpL 2 (γ.map (m + ·)) B = U ∧ S.compLpL 2 (γ.map (m + ·)) U = B := by
  obtain ⟨g, hg, hG, hB⟩ := p
  obtain ⟨V, hV⟩ := (cylindrical_limits_iff b e iota γ hcov 2 _ hg).mp ⟨B, hB⟩
  have hv := (hasGradient_iff_response_limit m).mpr ⟨g, hg, hG, hV⟩
  rw [r.unique m hγ hv]
  exact change_coordinates_limits b e iota γ hcov 2 _ hR hS hg hB hV

/-- The two weak fields correspond under linear contractions, hence have the same norm. -/
theorem correspond (p : ColumnGradient m b e iota hcov G B) (r : HasGradient m G U) :
    FieldsCorrespond B U := by
  obtain ⟨R, S, hr, hs, hR, hS⟩ := change_coordinates b e iota γ hcov
  exact ⟨R, S, hr, hs, p.coordinates hγ r hR hS⟩

private theorem columns_iff (p : ColumnGradient m b e iota hcov G B) (r : HasGradient m G U)
    (A : X → X →L[ℝ] Y) :
    (B =ᵐ[γ.map (m + ·)] hsColumns b e iota γ hcov ∘ A) ↔
      (U =ᵐ[γ.map (m + ·)] response γ ∘ A) := by
  obtain ⟨R, S, _, _, hR, hS⟩ := change_coordinates b e iota γ hcov
  obtain ⟨hB, hU⟩ := p.coordinates hγ r hR hS
  have hr := R.coeFn_compLpL B
  have hs := S.coeFn_compLpL U
  rw [hB] at hr
  rw [hU] at hs
  constructor
  · intro hb
    filter_upwards [hr, hb] with x hx he
    exact hx.trans ((congrArg R he).trans (hR _))
  · intro hu
    filter_upwards [hs, hu] with x hx he
    exact hx.trans ((congrArg S he).trans (hS _))

/-- The operator identity in Assumption A.1 is equivalent to the response
identity in `Compatible`. Take `A = fderiv ℝ g` for the chosen representative. -/
theorem restriction_iff (p : ColumnGradient m b e iota hcov G B) (r : HasGradient m G U)
    (A : X → X →L[ℝ] Y) :
    (∀ᵐ x ∂γ.map (m + ·), columnOperator e (B x) = (A x).comp iota) ↔
      (U =ᵐ[γ.map (m + ·)] response γ ∘ A) := by
  rw [← p.columns_iff hγ r A]
  exact columnOperator_ae_iff b e iota hcov

/-- Closability in columns. Sequences converging to the same operator can
only have one limiting derivative along the Cameron–Martin space. -/
theorem unique (p : ColumnGradient m b e iota hcov G B)
    (p' : ColumnGradient m b e iota hcov G C) : B = C := by
  obtain ⟨U, r⟩ := (exists_iff m b e iota hcov).mp ⟨B, p⟩
  obtain ⟨_, _, _, _, hR, hS⟩ := change_coordinates b e iota γ hcov
  exact (p.coordinates hγ r hR hS).2.symm.trans (p'.coordinates hγ r hR hS).2

/-- For Gaussian inputs the uniqueness hypothesis of `DIOL.gaussian_representation`
follows from closability in columns. -/
theorem closedAt (p : ColumnGradient m b e iota hcov G B) :
    ∀ g C, ColumnApproximation b e iota hcov g G C → C = B :=
  fun g _ hg => (p.unique hγ ⟨g, hg⟩).symm

/-- A common change of coordinates preserves the distance between two
derivative fields, even for unrelated approximating sequences. -/
theorem norm_sub_eq (p : ColumnGradient m b e iota hcov G B)
    (p' : ColumnGradient m b e iota hcov F C) (r : HasGradient m G U)
    (r' : HasGradient m F T) : ‖B - C‖ = ‖U - T‖ := by
  obtain ⟨R, S, hr, hs, hR, hS⟩ := change_coordinates b e iota γ hcov
  obtain ⟨hB, hU⟩ := p.coordinates hγ r hR hS
  obtain ⟨hC, hT⟩ := p'.coordinates hγ r' hR hS
  apply FieldsCorrespond.norm_eq
  exact ⟨R, S, hr, hs, by rw [map_sub, hB, hC], by rw [map_sub, hU, hT]⟩

/-- The directional objective is exactly the weighted Sobolev loss in columns. -/
theorem sobolev_loss (p : ColumnGradient m b e iota hcov G B)
    (p' : ColumnGradient m b e iota hcov F C) (r : HasGradient m G U)
    (r' : HasGradient m F T) (weight : ℝ) :
    loss (‖G - F‖ ^ 2) weight (r.direction hγ m) (r'.direction hγ m) =
      ‖G - F‖ ^ 2 + weight * ‖B - C‖ ^ 2 := by
  rw [r.sobolev_loss hγ m r', p.norm_sub_eq hγ p' r r']

end Fields

variable (hγ : ∫ v, id v ∂γ = 0)
include hγ

/-- Transfer an additional condition on the first derivative between the two domains. -/
private theorem exists_and_iff
    {P : Lp (lp (fun _ : κ => Y) 2) 2 (γ.map (m + ·)) → Prop}
    {Q : Lp (Lp Y 2 γ) 2 (γ.map (m + ·)) → Prop}
    (transfer : ∀ {B U}, FieldsCorrespond B U → (P B ↔ Q U)) :
    (∃ B, ColumnGradient m b e iota hcov G B ∧ P B) ↔ ∃ U, HasGradient m G U ∧ Q U := by
  constructor
  · rintro ⟨B, p, hB⟩
    obtain ⟨U, r⟩ := (exists_iff m b e iota hcov).mp ⟨B, p⟩
    exact ⟨U, r, (transfer (p.correspond hγ r)).mp hB⟩
  · rintro ⟨U, r, hU⟩
    obtain ⟨B, p⟩ := (exists_iff m b e iota hcov).mpr ⟨U, r⟩
    exact ⟨B, p, (transfer (p.correspond hγ r)).mpr hU⟩

variable {ι₂ ι₃ : Type*} [Countable ι₂] [Countable ι₃]
  (b₂ : HilbertBasis ι₂ ℝ (lp (fun _ : κ => Y) 2))
  (b₃ : HilbertBasis ι₃ ℝ (lp (fun _ : κ => lp (fun _ : κ => Y) 2) 2))

/-- The H² domain obtained by differentiating the columns once agrees with
the domain of two successive weak derivatives in response coordinates. -/
theorem exists_second_iff :
    (∃ B, ColumnGradient m b e iota hcov G B ∧ ∃ B₂, ColumnGradient m b₂ e iota hcov B B₂) ↔
      ∃ U, HasGradient m G U ∧ ∃ U₂, HasGradient m U U₂ := by
  refine exists_and_iff m b e iota hcov hγ ?_
  intro B U corr
  exact (exists_iff m b₂ e iota hcov).trans (corr.domain_iff m)

/-- Two more derivatives exist on either side of a change of output coordinates. -/
private theorem second_domain_iff {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    [CompleteSpace V] {A : Lp V 2 (γ.map (m + ·))} (corr : FieldsCorrespond G A) :
    (∃ P, HasGradient m G P ∧ ∃ P₂, HasGradient m P P₂) ↔
      ∃ R, HasGradient m A R ∧ ∃ R₂, HasGradient m R R₂ := by
  constructor
  · rintro ⟨P, p, hp⟩
    obtain ⟨R, r⟩ := (corr.domain_iff m).mp ⟨P, p⟩
    exact ⟨R, r, ((corr.derivative m hγ p r).domain_iff m).mp hp⟩
  · rintro ⟨R, r, hr⟩
    obtain ⟨P, p⟩ := (corr.domain_iff m).mpr ⟨R, r⟩
    exact ⟨P, p, ((corr.derivative m hγ p r).domain_iff m).mpr hr⟩

/-- The H³ domain uses three nested families of columns, with the same
Cameron–Martin basis at each differentiation. -/
theorem exists_third_iff :
    (∃ B, ColumnGradient m b e iota hcov G B ∧
      ∃ B₂, ColumnGradient m b₂ e iota hcov B B₂ ∧
      ∃ B₃, ColumnGradient m b₃ e iota hcov B₂ B₃) ↔
      ∃ U, HasGradient m G U ∧ ∃ U₂, HasGradient m U U₂ ∧ ∃ U₃, HasGradient m U₂ U₃ := by
  refine exists_and_iff m b e iota hcov hγ ?_
  intro B U corr
  exact (exists_second_iff m b₂ e iota hcov hγ b₃).trans (second_domain_iff m hγ corr)

end ColumnGradient

end DIOL
