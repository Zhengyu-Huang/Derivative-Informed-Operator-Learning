import DIOL.Bias
import DIOL.GraphAverage

/-!
# Learning smoothed derivatives (Theorem 4.2)

The mixed term determines the loss up to a scalar independent of the
surrogate. Taking the smoothed target as the surrogate shows that this
scalar is the squared residual. The same argument bounds the derivative
of a smoothed operator by its centered finite difference.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology
open scoped RealInnerProductSpace

namespace DIOL

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] [CompleteSpace Y]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)
  {G F : Lp Y 2 (γ.map (m + ·))} {U T : Lp (Lp Y 2 γ) 2 (γ.map (m + ·))}

namespace HasGradient

/-- The joint weak directional response in centered coordinates. -/
def direction (hγ : ∫ x, id x ∂γ = 0) (m : X)
    {G : Lp Y 2 (γ.map (m + ·))} {U : Lp (Lp Y 2 γ) 2 (γ.map (m + ·))}
    (p : HasGradient m G U) : Lp Y 2 (γ.prod γ) :=
  (p.directional m hγ).choose

theorem spec (p : HasGradient m G U) :
    WeakDerivative m LinearIsometry.id G U (p.direction hγ m) :=
  (p.directional m hγ).choose_spec

theorem norm_sq (p : HasGradient m G U) : ‖p.direction hγ m‖ ^ 2 = ‖U‖ ^ 2 := by
  simpa only [real_inner_self_eq_norm_sq] using
    (p.spec hγ m).pairing hγ m (p.spec hγ m)

/-- The part of the squared FD error independent of the surrogate. -/
def residual (G : Lp Y 2 (γ.map (m + ·))) (U : Lp (Lp Y 2 γ) 2 (γ.map (m + ·)))
    (t : ℝ) : ℝ := ‖Q (output hγ m G) t‖ ^ 2 - ‖ou hγ m (q t) U‖ ^ 2

/-- Separate the smoothed derivative error from the residual common to all surrogates. -/
theorem decomposition (p : HasGradient m G U) (r : HasGradient m F T) {t : ℝ} (ht : 0 < t) :
    ‖Q (output hγ m G) t - r.direction hγ m‖ ^ 2 =
      ‖T - ou hγ m (q t) U‖ ^ 2 + residual hγ m G U t := by
  rw [norm_sub_sq_real, norm_sub_sq_real, r.norm_sq, real_inner_comm,
    (r.spec hγ m).mixed hγ m (p.spec hγ m) ht, residual]
  ring

theorem residual_nonneg (p : HasGradient m G U) {t : ℝ} (ht : 0 < t) :
    0 ≤ residual hγ m G U t := by
  have a := p.averaged hγ m ht
  have h := sq_nonneg ‖Q (output hγ m G) t - a.direction hγ m‖
  rwa [p.decomposition hγ m a ht, sub_self, norm_zero, zero_pow (by decide : 2 ≠ 0),
    zero_add] at h

/-- Testing with the smoothed operator bounds its derivative by the FD norm. -/
theorem smoothed_bound (p : HasGradient m G U) {t : ℝ} (ht : 0 < t) :
    ‖ou hγ m (q t) U‖ ≤ ‖Q (output hγ m G) t‖ := by
  exact (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    (sub_nonneg.mp (p.residual_nonneg hγ m ht))

/-- One residual works for all surrogates, output terms and weights. -/
theorem smoothing (p : HasGradient m G U) :
    ∃ ζ : ℝ → ℝ, Tendsto ζ (𝓝[>] 0) (𝓝 0) ∧ ∀ t > 0, 0 ≤ ζ t ∧
      HasGradient m ((q t)⁻¹ • ou hγ m (q t) G) (ou hγ m (q t) U) ∧
      ∀ {F T} (r : HasGradient m F T) (L weight : ℝ),
        loss L weight (Q (output hγ m G) t) (r.direction hγ m) =
          L + weight * ‖T - ou hγ m (q t) U‖ ^ 2 + weight * ζ t := by
  refine ⟨residual hγ m G U, ?_, fun t ht =>
    ⟨p.residual_nonneg hγ m ht, p.averaged hγ m ht, ?_⟩⟩
  · have hlim : Tendsto (fun t => ‖Q (output hγ m G) t - p.direction hγ m‖ ^ 2)
        (𝓝[>] 0) (𝓝 0) := by
      simpa using ((((p.spec hγ m).firstOrder hγ m).convergence.sub
        (tendsto_const_nhds (x := p.direction hγ m))).norm.pow 2)
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
      (eventually_mem_nhdsWithin.mono fun _ ht => p.residual_nonneg hγ m ht) ?_
    filter_upwards [self_mem_nhdsWithin] with t ht
    rw [p.decomposition hγ m p ht]
    exact le_add_of_nonneg_left (sq_nonneg _)
  · intro F T r L weight
    rw [loss, p.decomposition hγ m r ht, mul_add, add_assoc]

end HasGradient

/-- Smoothing also gives a weak derivative for an L² limit of cylindrical
maps. At fixed t the endpoint evaluations are continuous on L². Applying
the smoothed bound to differences therefore makes the fields Cauchy. -/
theorem smoothed_limit {Gₙ : ℕ → Lp Y 2 (γ.map (m + ·))}
    {Uₙ : ℕ → Lp (Lp Y 2 γ) 2 (γ.map (m + ·))}
    (hG : Tendsto Gₙ atTop (𝓝 G)) (p : ∀ n, HasGradient m (Gₙ n) (Uₙ n))
    {t : ℝ} (ht : 0 < t) :
    ∃ A, HasGradient m (ou hγ m (q t) G) A ∧ ‖A‖ ≤ ‖Q (output hγ m G) t‖ := by
  let F := fun g : Lp Y 2 (γ.map (m + ·)) => Q (output hγ m g) t
  let P := fun n => ou hγ m (q t) (Uₙ n)
  have hz (s : ℝ) : Tendsto (fun n => output hγ m (Gₙ n) s) atTop (𝓝 (output hγ m G s)) :=
    ((Lp.compMeasurePreservingₗᵢ ℝ _ (η_law hγ m s)).continuous.tendsto _).comp hG
  have hq : Tendsto (fun n => F (Gₙ n)) atTop (𝓝 (F G)) :=
    tendsto_const_nhds.smul ((hz (α t)).sub (hz (-α t)))
  have hdist (i j : ℕ) : dist (P i) (P j) ≤ dist (F (Gₙ i)) (F (Gₙ j)) := by
    have he : F (Gₙ i - Gₙ j) = F (Gₙ i) - F (Gₙ j) := by
      simp only [F, Q, output, map_sub, smul_sub]
      abel
    have h := ((p i).sub m (p j)).smoothed_bound hγ m ht
    rw [map_sub] at h
    rw [dist_eq_norm, dist_eq_norm, ← he]
    exact h
  have hc : CauchySeq P := by
    apply Metric.cauchySeq_iff.mpr
    intro ε hε
    obtain ⟨n, hn⟩ := Metric.cauchySeq_iff.mp hq.cauchySeq ε hε
    exact ⟨n, fun i hi j hj => (hdist i j).trans_lt (hn i hi j hj)⟩
  obtain ⟨A, ha⟩ := cauchySeq_tendsto_of_complete hc
  refine ⟨q t • A, ?_, ?_⟩
  · have h₁ := ((ou hγ m (q t)).continuous.tendsto _).comp hG
    have hr : q t ∈ Set.Icc (-1 : ℝ) 1 := ⟨by linarith [q_pos t], (q_lt_one ht).le⟩
    exact (cylindricalGraph m γ Y).isClosed_topologicalClosure.mem_of_tendsto
      (h₁.prodMk_nhds (tendsto_const_nhds.smul ha))
      (Eventually.of_forall fun n => (p n).ou_gradient hγ m hr)
  · rw [norm_smul, Real.norm_of_nonneg (q_pos t).le]
    exact (mul_le_of_le_one_left (norm_nonneg _) (q_lt_one ht).le).trans
      (le_of_tendsto_of_tendsto' ha.norm hq.norm fun n => (p n).smoothed_bound hγ m ht)

end DIOL
