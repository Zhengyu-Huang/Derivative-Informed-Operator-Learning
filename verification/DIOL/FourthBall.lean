import DIOL.FourthMoment
import Mathlib.MeasureTheory.Function.ConvergenceInMeasure
import Mathlib.MeasureTheory.Function.L2Space

/-!
# Controlling fourth moments under mean-square limits

An L² limit of functions with a common L⁴ bound satisfies that bound.
Take a subsequence converging almost everywhere and apply Fatou's lemma.
-/

noncomputable section

open MeasureTheory Filter Set

namespace DIOL

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The L⁴ ball considered as a subset of L². -/
def fourthBall (μ : Measure Ω) (Y : Type*) [NormedAddCommGroup Y] (C : ℝ) : Set (Lp Y 2 μ) :=
  {f | eLpNorm f 4 μ ≤ ENNReal.ofReal C}

/-- A common fourth-moment bound passes to the mean-square limit. -/
theorem closed_fourthBall (μ : Measure Ω) (Y : Type*) [NormedAddCommGroup Y] (C : ℝ) :
    IsClosed (fourthBall μ Y C) := by
  apply IsSeqClosed.isClosed
  intro f g hf hg
  obtain ⟨n, _, hn⟩ := (tendstoInMeasure_of_tendsto_Lp hg).exists_seq_tendsto_ae
  apply (Lp.eLpNorm_lim_le_liminf_eLpNorm (p := 4)
    (fun i => Lp.aestronglyMeasurable (f (n i))) g hn).trans
  refine liminf_le_of_le (by isBoundedDefault) ?_
  intro b hb
  obtain ⟨i, hi⟩ := hb.exists
  exact hi.trans (hf (n i))

end DIOL
