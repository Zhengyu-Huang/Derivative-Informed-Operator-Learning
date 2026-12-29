import DIOL.Results

/-!
# From independent Gaussian draws to the sampled loss

One group consists of a centered base and M independent Gaussian noises.
Each input uses the same base and its own noise. For j < k the recovered
pair uses just three coordinates of the draw. Independence across draws
passes to the group losses without any independence assumption on pairs.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Real

namespace DIOL.GroupSample

/-- A centered base and the M noises used by a single group. -/
abbrev Draw (X : Type*) (M : ℕ) := X × (Fin M → X)

/-- The distribution of the random variables used to generate one group. -/
def law {X : Type*} [MeasurableSpace X] (γ : Measure X) (M : ℕ) : Measure (Draw X M) :=
  γ.prod (Measure.pi (fun _ : Fin M => γ))

variable {X Ω : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] {M : ℕ}

/-- Sample j from the common base, in the coordinates of Section 3.2. -/
def input (m : X) (t : ℝ) (j : Fin M) (z : Draw X M) : X :=
  m + exp (-t) • z.1 + (h t / √2) • z.2 j

/-- The rescaled midpoint (centered at m) and normalized difference. -/
def pair (m : X) (t : ℝ) (k : Pairs M) (z : Draw X M) : X × X :=
  let p := recover m t (input m t k.1.1 z, input m t k.1.2 z)
  (p.1 - m, p.2)

/-- Reconstructing the endpoints after recovery gives the two original
evaluations, in increasing label order. -/
theorem pair_endpoints (m : X) {t : ℝ} (ht : 0 < t) (k : Pairs M) (z : Draw X M) :
    endpoints m t (pair m t k z) = (input m t k.1.1 z, input m t k.1.2 z) := by
  have hh := h_pos ht
  have hs (y : X) : (h t / 2) • (h t)⁻¹ • y = (2 : ℝ)⁻¹ • y := by
    rw [smul_smul, show h t / 2 * (h t)⁻¹ = (2 : ℝ)⁻¹ by field_simp]
  rw [endpoints_eq m ht]
  simp only [pair, recover, add_sub_cancel_left, smul_inv_smul₀ (q_pos t).ne', hs]
  congr 1 <;> module

/-- Evaluating the centered FD along a pair requires no further calls to G. -/
theorem pair_fd {Y : Type*} [NormedAddCommGroup Y] [NormedSpace ℝ Y]
    (G : X → Y) (m : X) {t : ℝ} (ht : 0 < t) (k : Pairs M) (z : Draw X M) :
    centeredFD G m t (pair m t k z) =
      (h t)⁻¹ • (G (input m t k.1.2 z) - G (input m t k.1.1 z)) := by
  rw [centeredFD, pair_endpoints m ht]

/-- Inputs indexed by group and observation. -/
def inputs (m : X) (t : ℝ) (R : ℕ → Ω → Draw X M) (n : ℕ) (j : Fin M) : Ω → X :=
  input m t j ∘ R n

/-- Recovered inputs and directions indexed by group and unordered pair. -/
def pairs (m : X) (t : ℝ) (R : ℕ → Ω → Draw X M) (n : ℕ) (k : Pairs M) : Ω → X × X :=
  pair m t k ∘ R n

variable [MeasurableSpace X] [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ u, id u ∂γ = 0) (m : X) {t : ℝ}

include hγ in
/-- Every input has law ρ. -/
theorem input_law (ht : 0 < t) (j : Fin M) :
    MeasurePreserving (input m t j) (law γ M) (γ.map (m + ·)) := by
  have hc : cos (arccos (exp (-t))) = exp (-t) :=
    cos_arccos (by linarith [exp_pos (-t)]) (exp_le_one_iff.mpr (by linarith))
  have hs : sin (arccos (exp (-t))) = h t / √2 := by
    have he : exp (-t) ^ 2 = a t := by rw [sq, ← exp_add, a]; congr 1; ring
    rw [sin_arccos, he, h, sqrt_mul (by norm_num)]
    have : 0 < √(2 : ℝ) := by positivity
    field_simp
  have e : input m t j = η m (arccos (exp (-t))) ∘ Prod.map id (Function.eval j) := by
    funext z
    simp [input, η, ContinuousLinearMap.rotation_apply, hc, hs, add_assoc]
  rw [e]
  exact (η_law hγ m _).comp ((MeasurePreserving.id γ).prod
    (measurePreserving_eval (fun _ : Fin M => γ) j))

private theorem noise_law {B : Type*} [MeasurableSpace B] (μ : Measure B)
    [IsProbabilityMeasure μ] (k : Pairs M) :
    MeasurePreserving (fun w : Fin M → B => (w k.1.1, w k.1.2))
      (Measure.pi fun _ : Fin M => μ) (μ.prod μ) := by
  let ν := fun _ : Fin M => μ
  have h₁ := measurePreserving_eval ν k.1.1
  have h₂ := measurePreserving_eval ν k.1.2
  have hi := iIndepFun_pi (μ := ν) (X := fun _ => (id : B → B))
    (fun _ => measurable_id.aemeasurable)
  refine ⟨h₁.measurable.prodMk h₂.measurable, ?_⟩
  have hmap := (indepFun_iff_map_prod_eq_prod_map_map h₁.measurable.aemeasurable
    h₂.measurable.aemeasurable).mp (hi.indepFun k.2.ne)
  rw [h₁.map_eq, h₂.map_eq] at hmap
  exact hmap

include hγ in
/-- Every pair with distinct labels has the required joint law. -/
theorem pair_law (ht : 0 < t) (k : Pairs M) :
    MeasurePreserving (pair m t k) (law γ M) (γ.prod γ) := by
  have hp := (MeasurePreserving.id γ).prod (noise_law γ k)
  have h := (centered_group_law hγ m ht).comp hp
  simpa only [Function.comp_def, Prod.map, id, law, pair, input, groupPair] using h

variable {Y : Type*} [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  [MeasurableSpace Ω] {μ : Measure Ω}

include hγ in
/-- The sampling hypotheses of Theorems 4.1 and 4.4 follow from the draws
of whole groups. Pairwise independence across groups suffices. -/
theorem sampling (ht : 0 < t) (hM : 2 ≤ M) (R : ℕ → Ω → Draw X M)
    {s : Set ℕ} (h₀ : 0 ∈ s) (hlaw : ∀ n ∈ s, MeasurePreserving (R n) μ (law γ M))
    (hind : s.Pairwise fun i j => IndepFun (R i) (R j) μ)
    (G F : Lp Y 2 (γ.map (m + ·))) (S : Lp Y 2 (γ.prod γ)) (weight : ℝ) :
    (∀ j, MeasurePreserving (inputs m t R 0 j) μ (γ.map (m + ·))) ∧
    (∀ k, MeasurePreserving (pairs m t R 0 k) μ (γ.prod γ)) ∧
    Groups (fun n => sampledLoss m G F S t weight (inputs m t R n) (pairs m t R n)) μ s := by
  haveI : NeZero M := ⟨by omega⟩
  haveI : Nonempty (Pairs M) := pairs_nonempty hM
  have hx := input_law hγ m ht (M := M)
  have hz := pair_law hγ m ht (M := M)
  refine ⟨fun j => (hx j).comp (hlaw 0 h₀), fun k => (hz k).comp (hlaw 0 h₀), ?_⟩
  let L : Draw X M → ℝ := sampledLoss m G F S t weight (input m t) (pair m t)
  have hm (n : ℕ) (hn : n ∈ s) : AEMeasurable L (μ.map (R n)) := by
    rw [(hlaw n hn).map_eq]
    exact (group_expectation hγ m G F S t weight hx hz).1.aemeasurable
  have hr (n : ℕ) (hn : n ∈ s) := (hlaw n hn).measurable.aemeasurable (μ := μ)
  change Groups (fun n => L ∘ R n) μ s
  constructor
  · intro i hi j hj hij
    exact (hind hi hj hij).comp₀ (hr i hi) (hr j hj) (hm i hi) (hm j hj)
  · intro n hn
    have hi : IdentDistrib (R n) (R 0) μ μ :=
      ⟨hr n hn, hr 0 h₀, (hlaw n hn).map_eq.trans (hlaw 0 h₀).map_eq.symm⟩
    exact hi.comp_of_aemeasurable (hm n hn)

end DIOL.GroupSample
