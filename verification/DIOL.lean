import DIOL.Average
import DIOL.BestResponse
import DIOL.ColumnGradient
import DIOL.CovarianceRoot
import DIOL.ObservedLoss
import DIOL.Sharpness

/-!
# Derivative-informed operator learning without derivative data

Import this module for all results. `DIOL.gaussian_representation` treats any
finite input law satisfying the closability assumption of Section 2.2.
The finite-difference and squared-loss theorems for Gaussian inputs are in
the namespace `DIOL.HasGradient`.
-/
