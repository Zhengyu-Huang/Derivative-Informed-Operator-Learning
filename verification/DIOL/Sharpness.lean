import DIOL.ClosedGraph
import DIOL.Smoothing
import DIOL.ZeroSurrogate

/-!
# Zero-surrogate bias for weak derivatives

The second derivative domain is the domain of a closed derivative graph on
fields. The finite limit uses only the first two weak derivatives. For the
converse, OU smoothing produces points of this graph with controlled norms.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Filter Topology Real Set Asymptotics

namespace DIOL.WeakDerivative

variable {X Y V W : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  [NormedAddCommGroup V] [InnerProductSpace ℝ V]
  [NormedAddCommGroup W] [InnerProductSpace ℝ W]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)
  {J : V →ₗᵢ[ℝ] Lp Y 2 γ} {J₂ : W →ₗᵢ[ℝ] Lp V 2 γ}
  {G : Lp Y 2 (γ.map (m + ·))} {U : Lp V 2 (γ.map (m + ·))}
  {U₂ : Lp W 2 (γ.map (m + ·))} {D : Lp Y 2 (γ.prod γ)} {D₂ : Lp V 2 (γ.prod γ)}

/-- The exact limit of Δₜ/hₜ² under two weak derivatives. -/
theorem sharp_limit (p : WeakDerivative m J G U D) (r : WeakDerivative m J₂ U U₂ D₂) :
    Tendsto (normalizedDeficit (output hγ m G) D) (𝓝[>] 0) (𝓝 (‖U₂‖ ^ 2 / 4)) := by
  have h := (p.firstOrder hγ m).sharp_limit (r.firstOrder hγ m)
  rwa [(r.firstOrder hγ m).isometry, correlation_one, real_inner_self_eq_norm_sq] at h

variable [CompleteSpace V]

/-- The OU averages of the first derivative converge in L² even without
a second derivative. -/
theorem ou_tendsto (p : WeakDerivative m J G U D) :
    Tendsto (fun t => ou hγ m (q t) U) (𝓝[>] 0) (𝓝 U) := by
  have hq : Tendsto q (𝓝[>] 0) (𝓝[Icc (0 : ℝ) 1] 1) :=
    tendsto_nhdsWithin_iff.mpr ⟨(tendsto_nhdsWithin_iff.mp tendsto_q).1,
      eventually_mem_nhdsWithin.mono fun _ ht => q_mem ht⟩
  let f := correlation hγ m U U
  have hf := ((p.step hγ m p).continuous_next 1 (right_mem_Icc.mpr zero_le_one)).tendsto.comp hq
  have hb : Tendsto (fun t => 2 * (f 1 - f (q t))) (𝓝[>] 0) (𝓝 0) := by
    simpa [Function.comp_def, f] using (tendsto_const_nhds (x := (2 : ℝ))).mul
      ((tendsto_const_nhds (x := f 1)).sub hf)
  have he : Tendsto (fun t => ‖ou hγ m (q t) U - U‖ ^ 2) (𝓝[>] 0) (𝓝 0) :=
    tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hb
      (fun _ => sq_nonneg _) (fun t => ou_error_sq hγ m (q t) U)
  apply tendsto_iff_norm_sub_tendsto_zero.mpr
  simpa only [sqrt_sq (norm_nonneg _), sqrt_zero] using he.sqrt

end DIOL.WeakDerivative

namespace DIOL.HasGradient

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [MeasurableSpace X]
  [BorelSpace X] [SecondCountableTopology X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] [CompleteSpace Y]
  {γ : Measure X} [IsGaussian γ] (hγ : ∫ x, id x ∂γ = 0) (m : X)
  {G : Lp Y 2 (γ.map (m + ·))} {U : Lp (Lp Y 2 γ) 2 (γ.map (m + ·))}

/-- Each approximating field is itself cylindrical, so the smoothed bound
applies even when U has no weak derivative. -/
theorem smoothed_field (p : HasGradient m G U) {t : ℝ} (ht : 0 < t) :
    ∃ A, HasGradient m (ou hγ m (q t) U) A ∧ ‖A‖ ≤ ‖Q (output hγ m U) t‖ := by
  obtain ⟨_, Uₙ, _, hU, h⟩ := (hasGradient_iff m).mp p
  have hfield (n : ℕ) : ∃ V, HasGradient m (Uₙ n) V := by
    obtain ⟨g, hg, _, hu⟩ := h n
    have hf := hg.field γ
    obtain ⟨ha, hc, _, hb, hk⟩ := hf.regular
    obtain ⟨_, V, _, _, hv, _⟩ := smooth_operator γ m _ _ ha hc hb hk
    exact ⟨V, (cylindricalGraph m γ _).le_topologicalClosure ⟨_, hf, hu, hv⟩⟩
  choose V hV using hfield
  exact smoothed_limit hγ m hU hV ht

/-- The second-order limit, with no differentiability required beyond H². -/
theorem sharp_limit (p : HasGradient m G U) {V} (r : HasGradient m U V) :
    Tendsto (normalizedDeficit (output hγ m G) (p.direction hγ m))
      (𝓝[>] 0) (𝓝 (‖V‖ ^ 2 / 4)) :=
  (p.spec hγ m).sharp_limit hγ m (r.spec hγ m)

/-- Outside H² any bounded subsequence of the field differences would put
the limiting field in the closed derivative domain. -/
theorem sharp_divergence (p : HasGradient m G U) (hout : ¬ ∃ V, HasGradient m U V) :
    Tendsto (normalizedDeficit (output hγ m G) (p.direction hγ m)) (𝓝[>] 0) atTop := by
  choose! A hA hb using fun t (ht : 0 < t) => p.smoothed_field hγ m ht
  have hp := p.spec hγ m
  have hd := derivative_norm_tendsto_atTop (sobolevGraph m γ (Lp Y 2 γ))
    (cylindricalGraph m γ _).isClosed_topologicalClosure (hp.ou_tendsto hγ m)
    (D := A) (eventually_mem_nhdsWithin.mono fun t ht => hA t ht) hout
  exact (hp.firstOrder hγ m).sharp_divergence (output_hasCorrelation hγ m U U)
    (tendsto_atTop_mono' _ (eventually_mem_nhdsWithin.mono fun t ht => hb t ht) hd)

/-- For positive weight the zero-surrogate bias is O(t) exactly when
the first derivative field has a weak derivative. -/
theorem bias_isBigO_iff (p : HasGradient m G U) (L : ℝ) {weight : ℝ} (hw : 0 < weight) :
    (fun t => loss L weight (Q (output hγ m G) t) 0 - loss L weight (p.direction hγ m) 0)
      =O[𝓝[>] 0] (fun t => t) ↔ ∃ V, HasGradient m U V := by
  apply ((p.spec hγ m).firstOrder hγ m).bias_isBigO_iff _ (p.sharp_divergence hγ m) L hw
  rintro ⟨V, hV⟩
  exact ⟨_, p.sharp_limit hγ m hV⟩

end DIOL.HasGradient
