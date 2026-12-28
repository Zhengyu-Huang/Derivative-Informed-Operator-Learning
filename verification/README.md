# Lean 4 verification

This library formalizes the Gaussian directional representation, finite-difference estimates and squared-loss theory in *Derivative-Informed Operator Learning without Derivative Data*. In Lemma A.2 the directions are Gaussian and the input law can be any finite measure satisfying the closability assumption of Section 2.2. The finite-difference and loss estimates use Gaussian inputs.

**Scope of the loss estimates.** The Lean proofs cover (3.7)–(3.8) for a fixed surrogate. These formulas average squared output and directional errors without relative normalization. Both relative variants in Remark 3.3 lie outside the estimates. Section 5 uses unsquared relative errors in the [reaction–diffusion experiment](../script/NRD/train_utility.py) ($L^2$) and the [airfoil experiment](../script/NACA/train_utility.py) (surface-weighted $L^1$). Each error norm is divided by the corresponding output or output-increment norm, with machine epsilon as a lower bound on the denominator.

## Checking the proofs

Install [elan](https://github.com/leanprover/elan). The [toolchain](lean-toolchain) and [Lake package](lakefile.toml) pin Lean and Mathlib to 4.24.0. From the repository root, run

```sh
cd verification
lake exe cache get
lake --wfail build
lake --wfail test
```

The cache command retrieves precompiled Mathlib dependencies. The build checks every source module under [DIOL/](DIOL/). The [audit](Audit.lean) checks that [DIOL.lean](DIOL.lean) imports all of them, directly or transitively. It follows the kernel dependencies of every declaration, including private lemmas, and rejects any axiom outside `propext`, `Classical.choice` and `Quot.sound`. In particular, a proof using `sorry` introduces the rejected axiom `sorryAx`. The [GitHub Actions workflow](../.github/workflows/lean.yml) runs the build and audit with warnings treated as errors.

To inspect the theorem statements and their hypotheses, save the following as a new file `Check.lean` in `verification/` and run `lake env lean Check.lean` from that directory. The two `#print axioms` commands show the dependencies of Lemma A.2 and Theorem 4.4.

```lean
import DIOL

#check DIOL.exists_covariance_root
#check DIOL.existsUnique_columnOperator
#check DIOL.ColumnApproximation
#check DIOL.gaussian_representation
#check DIOL.ColumnGradient.unique
#check DIOL.ColumnGradient.closedAt
#check DIOL.ColumnGradient.restriction_iff
#check DIOL.ColumnGradient.norm_sub_eq
#check DIOL.ColumnGradient.sobolev_loss
#check DIOL.ColumnGradient.exists_second_iff
#check DIOL.ColumnGradient.exists_third_iff
#check DIOL.HasGradient.gaussian_representation
#check DIOL.HasGradient.finite_difference
#check DIOL.GroupSample.observedLoss
#check DIOL.GroupSample.observedEmpirical_ae_all
#check DIOL.HasGradient.observed_consistency
#check DIOL.HasGradient.smoothing
#check DIOL.HasGradient.best_response
#check DIOL.HasGradient.observed_empirical_rate
#check DIOL.HasGradient.bias_isBigO_iff
#print axioms DIOL.gaussian_representation
#print axioms DIOL.HasGradient.observed_empirical_rate
```

## Guide to the results

Unqualified names in the table are in the `DIOL.HasGradient` namespace.

| Paper | Lean declarations | Conclusion |
| --- | --- | --- |
| Lemma A.2 | [`DIOL.gaussian_representation`](DIOL/GaussianRepresentation.lean) | Every approximating sequence yields the same limit in $L^2_{\rho\otimes\gamma}$. Its second moment equals the squared derivative norm. Under Assumption A.1 it agrees with the classical action almost everywhere. |
| Lemma 3.1 | [`finite_difference`, `first_order_rate`, `second_order_rate`](DIOL/Stability.lean) | The centered differences are stable with constant one and converge in mean square. The squared error is $O(h_t^2)$ in $H^2$ and $O(h_t^4)$ in $H^3$. |
| Theorem 4.1 | [`observed_unbiased`, `observed_consistency`](DIOL/ObservedLoss.lean) | At fixed $t>0$, the empirical loss is unbiased for the population loss and converges to it almost surely. The population loss tends to the Sobolev loss as $t\downarrow0$. |
| Theorem 4.2 | [`ou_gradient`, `averaged`](DIOL/GraphAverage.lean), [`smoothing`](DIOL/Smoothing.lean) | The derivative of $q_t^{-1}\mathcal P_{\tau_t}\mathcal G$ is $\mathcal P_{\tau_t}D_{\mathbb H}\mathcal G$. The residual is nonnegative, independent of the surrogate and tends to zero. |
| Appendix C.2 | [`best_response`](DIOL/BestResponse.lean) | For almost every input, the Pythagorean identity holds simultaneously for all responses in the closed linear subspace of $L^2_\gamma(\mathbb Y)$. |
| Theorem 4.4 | [`observed_empirical_rate`](DIOL/ObservedLoss.lean) | For a target and surrogate in $W^{1,4}\cap H^2$, the root-mean-square error is bounded by $C(h_t^2+N^{-1/2})$ uniformly over $t>0$, $N\geq1$ and $M\geq2$. |
| Appendix C.4 | [`sharp_limit`, `sharp_divergence`, `bias_isBigO_iff`](DIOL/Sharpness.lean) | For the zero surrogate, $\Delta_t/h_t^2$ tends to $\lVert D_{\mathbb H}^2\mathcal G\rVert^2/4$ in $H^2$ and diverges otherwise. For positive weight the bias is $O(t)$ exactly in $H^2$. |

## Inputs and notation

**General input law (Lemma A.2).** Take $(x,v)\sim\rho\otimes\gamma$. In [`ColumnApproximation`](DIOL/GaussianRepresentation.lean), a cylindrical sequence converges to `G` in mean square and its derivative columns converge to `B` in mean square. The hypothesis `closedAt` says that every such sequence for `G` has the same column limit `B`. This is the consequence of closability used in the proof. Only the direction law $\gamma$ carries the Gaussian assumption.

**Gaussian inputs.** For the remaining results, write $x=m+u$ with $(u,v)\sim\gamma\otimes\gamma$. The input law $\rho$ is `γ.map (m + ·)`. The assumption `[IsGaussian γ]` and the centering equation `hγ` specify the direction law. [`ColumnGradient.closedAt`](DIOL/ColumnGradient.lean) proves the uniqueness hypothesis of Lemma A.2 in this case. [`HasGradient.gaussian_representation` and `HasGradient.classical`](DIOL/Stability.lean) give the corresponding identities in centered coordinates. The variables [`a`, `h`, `q` and `α`](DIOL/Parameters.lean) denote $a_t=e^{-2t}$, $h_t=\sqrt{2(1-a_t)}$, $q_t=\sqrt{(1+a_t)/2}$ and $\alpha_t=\arcsin(h_t/2)$.

**Directions.** For $\mathcal C=\iota\iota^*$, [`FactorsCovariance.scalar`](DIOL/Covariance.lean) derives the scalar variance formula by Parseval. The same file constructs an injective Hilbert–Schmidt embedding from the Gaussian law using the adjoint of the scalar response map into the closure of its range. [`exists_covariance_root`](DIOL/CovarianceRoot.lean) constructs a positive square root of the covariance on the real Hilbert space. [`rootEmbedding`](DIOL/SquareRoot.lean) realizes the Cameron–Martin space of Section 2.1 as the range of this root with the inverse-root norm, including for a nontrivial kernel.

**Weak derivatives.** [`Cylindrical`](DIOL/Cylindrical.lean) consists of finite sums of smooth bounded coefficients of finitely many linear coordinates, with bounded derivatives of every order. The derivative of a smooth map can be represented by its [Hilbert–Schmidt columns](DIOL/HilbertSchmidt.lean) or by the response $v\mapsto D\mathcal G(x)[v]$ in $L^2_\gamma(\mathbb Y)$. [`HasGradient m G U`](DIOL/SobolevGraph.lean) means that $(G,U)$ belongs to the closure of this graph in the two mean-square spaces. [`HasGradient4`](DIOL/CylindricalFourth.lean) requires approximation in both $L^4$ norms. The [domain equivalences](DIOL/SobolevCoordinates.lean) use the same approximating sequence in both representations.

**Hilbert–Schmidt operators.** For a Hilbert basis $(e_j)$ of $\mathbb H$, [`existsUnique_columnOperator`](DIOL/ColumnOperator.lean) reconstructs the unique bounded operator $A$ from any square-summable family $(A e_j)_j$ and identifies its squared Hilbert–Schmidt norm with the sum of the squared column norms. [`ColumnGradient`](DIOL/ColumnGradient.lean) uses the mean-square limit of these columns. Its theorems `unique`, `norm_sub_eq` and `sobolev_loss` establish uniqueness of the derivative, equality of the derivative errors in the two representations and equality of the Sobolev losses.

**Higher derivatives.** In response coordinates, the next two derivatives satisfy `HasGradient m U U₂` and `HasGradient m U₂ U₃`. [`FieldsCorrespond.derivative`](DIOL/Postcomposition.lean) shows that the correspondence and equality of norms persist under differentiation. The theorems [`ColumnGradient.exists_second_iff` and `ColumnGradient.exists_third_iff`](DIOL/ColumnGradient.lean) identify the resulting $H^2$ and $H^3$ domains with the nested column domains. They use the same Cameron–Martin basis at each order and countable Hilbert bases of the successive output spaces.

**Observed loss.** [`GroupSample.observedLoss`](DIOL/ObservedLoss.lean) implements (3.7) using target labels and the classical surrogate derivative at the rescaled midpoint. The target function `g` can be any representative of `G`. The surrogate `f` satisfies [`Compatible`](DIOL/Compatibility.lean), the response form of Assumption A.1. [`ColumnGradient.restriction_iff`](DIOL/ColumnGradient.lean) identifies its derivative restriction with the one in the paper. At each fixed $t>0$, `GroupSample.observedEmpirical_ae_all` identifies (3.8) with the empirical loss in [weak response coordinates](DIOL/Training.lean) almost surely for all sample sizes at once.

**Groups.** [`GroupSample.law`](DIOL/GroupSample.lean) is the product of one centered Gaussian base and $M$ independent noises. `GroupSample.pair_fd` reconstructs the centered difference from the two observed outputs. Each group contributes an average over the $M$ inputs and an average over all unordered pairs $j<k$. Unbiasedness uses only each group's law. Pairwise independence across groups suffices for the [strong law and variance identity](DIOL/Sampling.lean). The finite-sample bound constrains only indices below $N$. Pairs from the same group may be dependent.

## Proof structure

* **Appendix A.3.** [`gaussian_isometry`](DIOL/Directional.lean) identifies the squared Hilbert–Schmidt norm at each input with the second moment over Gaussian directions. [`ColumnApproximation.exists_response`](DIOL/GaussianRepresentation.lean) integrates this identity over the input law and applies it to differences. Convergence of the columns then gives a common limit for the directional derivatives.
* **Appendix B.** [`Q_output_ae`](DIOL/GaussianL2.lean) identifies the difference of rotated outputs with the centered FD. A [rotation with a fresh direction](DIOL/RotationTest.lean) gives the mixed term. [Uniform limits of correlations](DIOL/Approximation.lean) extend the integral identity to weak derivatives. The [stability and rate estimates](DIOL/FiniteDifference.lean) then use scalar integrals and inner products.
* **Appendices C.2 and C.4.** [`ou_ae`](DIOL/Average.lean) identifies the OU operator with its Gaussian integral on $L^2$. Averaging [affine input changes in a closed graph](DIOL/Transition.lean) proves the chain rule. Testing the loss decomposition with the smoothed target bounds its derivative by the finite difference. Applying this bound to differences of approximations gives [`smoothed_limit`](DIOL/Smoothing.lean). [Weak compactness and closedness](DIOL/ClosedGraph.lean) give the converse in the sharpness result.
* **Appendix C.3.** The [Gaussian fourth-moment estimate](DIOL/FourthMoment.lean) has constant $3$. The [mean value inequality along the rotation](DIOL/MomentControl.lean) and [Fatou's lemma](DIOL/FourthBall.lean) give uniform moment bounds. [`empirical_error_bound`](DIOL/Rate.lean) separates the bias and sampling constants.

The transport extension, parameter optimization and numerical experiments are outside the scope of the formalization.
