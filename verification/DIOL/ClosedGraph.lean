import Mathlib.Analysis.InnerProductSpace.Dual
import Mathlib.Analysis.Normed.Module.WeakDual
import Mathlib.Analysis.NormedSpace.HahnBanach.Separation

/-!
# Closedness argument for the converse in Appendix C.4

For a closed linear graph, a strongly convergent family of inputs and a bounded
family of derivatives give a point in the graph above the limit. Banach–Alaoglu
and the Riesz representation theorem supply a weak limit of the derivatives.
This proof uses a finer filter to avoid a separability assumption.
-/

noncomputable section

open Filter Topology Metric InnerProductSpace
open scoped RealInnerProductSpace

namespace DIOL

variable {ι E H : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]
  {l : Filter ι} {X : ι → E} {D : ι → H} {x : E}

private theorem weak_limit [l.NeBot] {R : ℝ} (hb : ∀ᶠ i in l, ‖D i‖ ≤ R) :
    ∃ y : H, ∀ f : StrongDual ℝ H,
      Tendsto (fun i => f (D i)) (Ultrafilter.of l : Filter ι) (𝓝 (f y)) := by
  let T : H → WeakDual ℝ H := fun v => StrongDual.toWeakDual (toDual ℝ H v)
  let U := Ultrafilter.of l
  have hball : (Ultrafilter.map (T ∘ D) U : Filter (WeakDual ℝ H)) ≤
      𝓟 (WeakDual.toStrongDual ⁻¹' closedBall (0 : StrongDual ℝ H) R) := by
    rw [Ultrafilter.coe_map, le_principal_iff, mem_map]
    apply Ultrafilter.of_le l
    filter_upwards [hb] with i hi
    change dist (toDual ℝ H (D i)) 0 ≤ R
    simpa using hi
  obtain ⟨w, _, hw⟩ := (WeakDual.isCompact_closedBall ℝ (0 : StrongDual ℝ H) R
    ).ultrafilter_le_nhds _ hball
  rw [Ultrafilter.coe_map] at hw
  obtain ⟨y, hy⟩ := (toDual ℝ H).surjective (WeakDual.toStrongDual w)
  have he : w = T y := WeakDual.toStrongDual.injective hy.symm
  rw [he] at hw
  refine ⟨y, fun f => ?_⟩
  obtain ⟨z, rfl⟩ := (toDual ℝ H).surjective f
  have ht : Tendsto (T ∘ D) (U : Filter ι) (𝓝 (T y)) := hw
  have hz := ((WeakDual.eval_continuous z).tendsto (T y)).comp ht
  change Tendsto (fun i => ⟪D i, z⟫) _ (𝓝 ⟪y, z⟫) at hz
  simpa only [toDual_apply, real_inner_comm z] using hz

/-- If the smoothed fields have bounded derivatives, the limiting field lies
in the domain of the closed derivative. -/
theorem mem_domain_of_bounded [l.NeBot] (Γ : Submodule ℝ (E × H))
    (hΓ : IsClosed (Γ : Set (E × H))) (hx : Tendsto X l (𝓝 x))
    (hgraph : ∀ᶠ i in l, (X i, D i) ∈ Γ) {R : ℝ} (hb : ∀ᶠ i in l, ‖D i‖ ≤ R) :
    ∃ y, (x, y) ∈ Γ := by
  obtain ⟨y, hy⟩ := weak_limit hb
  refine ⟨y, ?_⟩
  by_contra hn
  obtain ⟨f, u, hu, hstrict⟩ := geometric_hahn_banach_closed_point Γ.convex hΓ hn
  have hleft := ((f.comp (ContinuousLinearMap.inl ℝ E H)).continuous.tendsto x).comp
    (hx.mono_left (Ultrafilter.of_le l))
  have hright := hy (f.comp (ContinuousLinearMap.inr ℝ E H))
  have hadd (a : E) (b : H) : f (a, 0) + f (0, b) = f (a, b) := by
    rw [← map_add]
    simp
  have hh := hleft.add hright
  change Tendsto (fun i => f (X i, 0) + f (0, D i)) _ (𝓝 (f (x, 0) + f (0, y))) at hh
  simp only [hadd] at hh
  apply hstrict.not_ge
  apply le_of_tendsto hh
  exact (hgraph.filter_mono (Ultrafilter.of_le l)).mono fun i hi => (hu _ hi).le

/-- Outside the domain the derivative norms must diverge, even without
monotonicity of the normalized energy deficit. -/
theorem derivative_norm_tendsto_atTop (Γ : Submodule ℝ (E × H))
    (hΓ : IsClosed (Γ : Set (E × H))) (hx : Tendsto X l (𝓝 x))
    (hgraph : ∀ᶠ i in l, (X i, D i) ∈ Γ) (hn : ¬ ∃ y, (x, y) ∈ Γ) :
    Tendsto (fun i => ‖D i‖) l atTop := by
  refine tendsto_atTop.2 fun R => ?_
  by_contra hf
  have hfreq : ∃ᶠ i in l, ‖D i‖ < R := by simpa only [not_le] using (not_eventually.mp hf)
  let l' := l ⊓ 𝓟 {i | ‖D i‖ < R}
  haveI : l'.NeBot := frequently_iff_neBot.mp hfreq
  have hle : l' ≤ l := inf_le_left
  have hb : ∀ᶠ i in l', ‖D i‖ < R := inf_le_right (α := Filter ι) (mem_principal_self _)
  exact hn (mem_domain_of_bounded Γ hΓ (hx.mono_left hle)
    (hgraph.filter_mono hle) (hb.mono fun _ hi => hi.le))

end DIOL
