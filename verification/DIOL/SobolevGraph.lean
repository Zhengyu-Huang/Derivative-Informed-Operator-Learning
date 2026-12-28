import DIOL.Cylindrical

/-!
# The Sobolev space defined by cylindrical approximation

We use Gaussian responses as coordinates for the Hilbert–Schmidt derivative
field. The norm identity in DIOL.LinearResponse applies also to differences.
The first-order Sobolev graph is the closure of the pairs (G, D_H G) for
smooth cylindrical G, in the product of the two mean-square spaces.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology

namespace DIOL

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  {γ : Measure X} [IsGaussian γ] (m : X)

/-- The smooth graph in response coordinates. -/
def cylindricalGraph (γ : Measure X) [IsGaussian γ] (Y : Type*) [NormedAddCommGroup Y]
    [InnerProductSpace ℝ Y] : Submodule ℝ
    (Lp Y 2 (γ.map (m + ·)) × Lp (Lp Y 2 γ) 2 (γ.map (m + ·))) where
  carrier := {p | ∃ g : X → Y, Cylindrical g ∧ p.1 =ᵐ[γ.map (m + ·)] g ∧
    p.2 =ᵐ[γ.map (m + ·)] response γ ∘ fderiv ℝ g}
  zero_mem' := by
    refine ⟨_, Cylindrical.zero, Lp.coeFn_zero _ _ _, ?_⟩
    filter_upwards with x
    simp
  add_mem' := by
    rintro ⟨G,U⟩ ⟨F,T⟩ ⟨g,hg,hG,hU⟩ ⟨f,hf,hF,hT⟩
    refine ⟨_, hg.add hf, ?_, ?_⟩
    · filter_upwards [Lp.coeFn_add G F, hG, hF] with x h a b
      exact h.trans (congrArg₂ (· + ·) a b)
    · filter_upwards [Lp.coeFn_add U T, hU, hT] with x h a b
      refine h.trans ?_
      simp only [Pi.add_apply, a, b, Function.comp_apply,
        ((hg.regular.1 x).fun_add (hf.regular.1 x)).fderiv, map_add]
  smul_mem' := by
    rintro c ⟨G,U⟩ ⟨g,hg,hG,hU⟩
    refine ⟨_, hg.smul c, ?_, ?_⟩
    · filter_upwards [Lp.coeFn_smul c G, hG] with x h a
      exact h.trans (congrArg (c • ·) a)
    · filter_upwards [Lp.coeFn_smul c U, hU] with x h a
      refine h.trans ?_
      rw [Pi.smul_apply, a, Function.comp_apply, Function.comp_apply,
        ((hg.regular.1 x).fun_const_smul c).fderiv, map_smul]

/-- The closed derivative graph of Appendix A.1. -/
def sobolevGraph (γ : Measure X) [IsGaussian γ] (Y : Type*) [NormedAddCommGroup Y]
    [InnerProductSpace ℝ Y] := (cylindricalGraph m γ Y).topologicalClosure

variable {G F : Lp Y 2 (γ.map (m + ·))} {U T : Lp (Lp Y 2 γ) 2 (γ.map (m + ·))}

/-- Membership with specified weak derivative, in the notation of Section 2.2. -/
def HasGradient (G : Lp Y 2 (γ.map (m + ·))) (U : Lp (Lp Y 2 γ) 2 (γ.map (m + ·))) : Prop :=
  (G, U) ∈ sobolevGraph m γ Y

/-- Sequential form of the graph closure in the two mean-square spaces. -/
theorem hasGradient_iff :
    HasGradient m G U ↔ ∃ Gₙ Uₙ, Tendsto Gₙ atTop (𝓝 G) ∧ Tendsto Uₙ atTop (𝓝 U) ∧
      ∀ n : ℕ, (Gₙ n, Uₙ n) ∈ cylindricalGraph m γ Y := by
  change (G, U) ∈ closure (cylindricalGraph m γ Y : Set
    (Lp Y 2 (γ.map (m + ·)) × Lp (Lp Y 2 γ) 2 (γ.map (m + ·)))) ↔ _
  rw [mem_closure_iff_seq_limit]
  constructor
  · rintro ⟨p, hp, h⟩
    exact ⟨fun n => (p n).1, fun n => (p n).2, (continuous_fst.tendsto _).comp h,
      (continuous_snd.tendsto _).comp h, hp⟩
  · rintro ⟨_, _, h₁, h₂, h⟩
    exact ⟨_, h, h₁.prodMk_nhds h₂⟩

theorem HasGradient.sub (p : HasGradient m G U) (r : HasGradient m F T) :
    HasGradient m (G - F) (U - T) :=
  (sobolevGraph m γ Y).sub_mem p r

theorem HasGradient.smul (p : HasGradient m G U) (a : ℝ) :
    HasGradient m (a • G) (a • U) :=
  (sobolevGraph m γ Y).smul_mem a p

/-- A smooth cylindrical pair has a classical directional response. -/
theorem smoothData_of_cylindrical (p : (G, U) ∈ cylindricalGraph m γ Y) :
    ∃ d, SmoothData m LinearIsometry.id G U d := by
  obtain ⟨g, hg, hG, hU⟩ := p
  obtain ⟨ha, hc, _, hb, hk⟩ := hg.regular
  obtain ⟨F, T, d, hf, ht, _, hd⟩ := smooth_operator γ m g _ ha hc hb hk
  have he : G = F := Lp.ext (hG.trans hf.symm)
  have he' : U = T := Lp.ext (hU.trans ht.symm)
  exact ⟨d, he.symm ▸ he'.symm ▸ hd⟩

variable [CompleteSpace Y] (hγ : ∫ x, id x ∂γ = 0)
include hγ

/-- Construct the directional response from the two limits in the definition
of the Sobolev space. -/
theorem HasGradient.directional (p : HasGradient m G U) :
    ∃ D, WeakDerivative m LinearIsometry.id G U D := by
  obtain ⟨_, _, hG, hU, h⟩ := (hasGradient_iff m).mp p
  exact exists_directional hγ m hG hU fun n => smoothData_of_cylindrical m (h n)

/-- Closability in the Gaussian setting follows from uniqueness of the
mean-square finite-difference limit. -/
theorem HasGradient.unique (p : HasGradient m G U) (r : HasGradient m G T) : U = T := by
  obtain ⟨_, hp⟩ := p.directional m hγ
  obtain ⟨_, hr⟩ := r.directional m hγ
  exact (hp.unique hγ m hr).2

end DIOL
