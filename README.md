# Derivative-Informed Operator Learning without Derivative Data

Derivative-informed operator learning (DIOL) trains a surrogate $\widetilde{\mathcal{G}}_\theta$ to match the outputs and directional derivatives of a target operator $\mathcal{G}\colon\mathbb{X}\to\mathbb{Y}$. The population objective is the **Sobolev loss**

```math
\begin{aligned}
L_{\mathrm{value}}(\theta)
&= \mathbb{E}_{x\sim\rho}
\lVert\mathcal{G}(x)-\widetilde{\mathcal{G}}_\theta(x)\rVert_{\mathbb{Y}}^2,\\
L_{\mathrm{Sobolev}}(\theta;\lambda)
&= L_{\mathrm{value}}(\theta)
+ \lambda\mathbb{E}_{(x,v)\sim\rho\otimes\gamma}
\lVert\partial_v\mathcal{G}(x)-\partial_v\widetilde{\mathcal{G}}_\theta(x)\rVert_{\mathbb{Y}}^2.
\end{aligned}
```

Here the input $x\sim\rho$ and the centered Gaussian direction $v\sim\gamma$ are independent, and $\lambda>0$ weights the derivative error.

We use Ornstein–Uhlenbeck transitions to generate groups of $M=3$ correlated inputs. Within each group, we approximate directional derivatives using centered finite differences of the simulator outputs.

The [Lean 4 verification](verification/) proves the Gaussian directional representation for any input law satisfying the paper's closability assumption. For Gaussian inputs and a fixed surrogate, it also verifies the finite-difference and loss estimates for squared errors without relative normalization. The two experiments below train with an **unsquared relative loss**, which these estimates do not cover.

In both examples, we compare a Fourier neural operator (FNO) trained on outputs alone with the same architecture trained using DIOL (DIOL-FNO). For both models, the plots show mean relative test errors over five independent runs. Error bars indicate one standard deviation.

## Inverse problem for nonlinear reaction–diffusion

For a fixed source $f$ on the unit square $\Omega=(0,1)^2$, the solution $u$ satisfies

$$
\begin{aligned}
-\nabla\cdot\bigl(e^{a(s)}\nabla u(s)\bigr)+u(s)^3 &= f(s) && s\in\Omega,\\
u(s) &= 0 && s\in\partial\Omega.
\end{aligned}
$$

**Learned map.** The FNO approximates the solution operator $\mathcal{G}\colon a\mapsto u$, which maps the log-diffusivity field $a$ to the PDE solution $u$.

![Sample source term, log-diffusivity field, and solution with sensor locations](data/NRD/data/m3_t2p5e-3_val512_test512_d1e-3/figures/NRD_visualization_sample.png)

**Test errors.** DIOL-FNO achieves lower relative $L^2$ errors than FNO for both the solution and its Jacobian–vector products (JVPs). With larger training sets, its accuracy is comparable to that reported for DIFNO, which requires derivative labels.

![Relative solution and JVP errors versus the number of training labels](data/NRD/data/m3_t2p5e-3_val512_test512_d1e-3/figures/NRD_test_error_mean_std.png)

**Inverse problem.** We recover $a$ from observations of $u$ on a $10\times10$ sensor grid with 1% Gaussian noise. The field $a_\star$ used to generate the observations lies outside the training distribution. We minimize a regularized least-squares objective.

We measure relative $L^2$ errors against the finite-element reconstruction. With 6,144 training labels, the relative errors are **12.16% for DIOL-FNO** and **14.76% for FNO**.

![Finite-element reference, DIOL-FNO reconstruction at each iteration, and regularized least-squares objective](data/convergence_gifs/DIOL-FNO_NRD.gif)

[NRD experiment details](script/NRD/README.md)

## Transonic airfoil optimization

At Mach 0.80 and an angle of attack of $1.25^\circ$, we use SU2 to solve the steady compressible Euler equations

$$
\nabla\cdot(\rho\boldsymbol{v})=0,\qquad
\nabla\cdot(\rho\boldsymbol{v}\otimes\boldsymbol{v}+p\mathbb{I})=0,\qquad
\nabla\cdot\bigl((E+p)\boldsymbol{v}\bigr)=0.
$$

Here $\rho$, $\boldsymbol{v}$, $p$, and $E$ denote density, velocity, pressure, and total energy per unit volume. The velocity satisfies $\boldsymbol{v}\cdot\boldsymbol{n}=0$ on the airfoil surface $\Gamma$.

**Learned map.** The FNO takes the airfoil geometry $g=(g_l,g_u)$ as input and predicts the surface pressure coefficient

$$
\mathcal{G}\colon g\mapsto C_p=\frac{p-p_\infty}{\rho_\infty|\boldsymbol{v}_\infty|^2/2}.
$$

Using the predicted pressure distribution, we optimize the Hicks–Henne coefficients $\boldsymbol{\alpha}\in\mathbb{R}^{38}$ to minimize the drag coefficient $C_d$ subject to lift, pitching-moment, and thickness constraints.

![Two sample airfoils with surface pressure coefficients and SU2 pressure fields](data/NACA/data/m3_t2p5e-3_val512_test512_d1e-3/figures/NACA_visualization_sample.png)

**Test errors.** DIOL-FNO achieves lower relative $L^1$ errors than FNO for both $C_p$ and its JVPs at every training set size tested. Even with **one-eighth as many labels** (3,072 vs. 24,576), DIOL-FNO achieves a lower mean error in $C_p$ (0.696% vs. 0.712%) and a lower JVP error.

![Relative pressure, drag, and JVP errors for FNO and DIOL-FNO](data/NACA/data/m3_t2p5e-3_val512_test512_d1e-3/figures/NACA_test_error_mean_std.png)

**Shape optimization.** With 24,576 training labels, both methods yield feasible designs. The drag coefficients verified by SU2 are **0.00155** for DIOL-FNO and **0.00210** for FNO.


![SU2 reference and evolving DIOL-FNO design with pressure fields and the drag objective history](data/convergence_gifs/DIOL-FNO_NACA.gif)

[NACA experiment details](script/NACA/README.md)

---

We welcome questions, feedback, and discussion about the method and experiments.

## Reference

Lianghao Cao and Daniel Zhengyu Huang. *Derivative-Informed Operator Learning without Derivative Data*. [arXiv:2612.46102](https://arxiv.org/abs/2612.46102), 2026.
<!-- Add the arXiv link once the identifier is available. -->
