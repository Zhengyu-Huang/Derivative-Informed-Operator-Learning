# Derivative-Informed Operator Learning without Derivative Data

Our approach to derivative-informed operator learning (DIOL) requires only forward simulations. We use Ornstein–Uhlenbeck transitions to generate groups of correlated inputs. A Fourier neural operator (FNO) learns to predict the simulator outputs. Within each group, centered finite differences between pairs of outputs also supervise the FNO’s Jacobian–vector products (JVPs).

Both examples compare the resulting model (DIOL-FNO) with a standard FNO trained on outputs alone.

## Bayesian inversion for nonlinear reaction–diffusion

The FNO maps a log-diffusivity field to the solution of a nonlinear reaction–diffusion equation. We invert this map to recover the field from 100 noisy observations.

![Sample source term, log-diffusivity field, and solution with sensor locations](data/NRD/data/m3_t2p5e-3_val512_test512_d1e-3/figures/NRD_visualization_sample.png)

**Test errors.** With 768 training labels, the mean relative JVP error is 9.54% for DIOL-FNO and 11.04% for FNO.

![Relative solution and JVP errors versus the number of training labels](data/NRD/data/m3_t2p5e-3_val512_test512_d1e-3/figures/NRD_test_error_mean_std.png)

**Bayesian inversion.** With 6,144 training labels, the DIOL-FNO maximum a posteriori (MAP) estimate has a relative $L^2$ error of **12.16%** against the finite-element MAP estimate.

![DIOL-FNO reconstruction alongside the finite-element MAP reference and the objective history](data/convergence_gifs/DIOL-FNO_NRD.gif)

[NRD experiment details](script/NRD/README.md)

## Transonic airfoil optimization

The FNO maps airfoil geometry to the surface pressure coefficient at Mach 0.80. We optimize 38 shape parameters to minimize drag subject to lift, pitching-moment, and thickness constraints.

![Two sample airfoils with surface pressure coefficients and SU2 pressure fields](data/NACA/data/m3_t2p5e-3_val512_test512_d1e-3/figures/NACA_visualization_sample.png)

**Test errors.** DIOL-FNO achieves a lower mean relative pressure coefficient error with 3,072 labels (0.696%) than FNO with 24,576 labels (0.712%).

![Relative pressure, drag, and JVP errors for FNO and DIOL-FNO](data/NACA/data/m3_t2p5e-3_val512_test512_d1e-3/figures/NACA_test_error_mean_std.png)

**Shape optimization.** With 24,576 training labels, DIOL-FNO finds a feasible design with an SU2-verified drag coefficient of **0.00155**.

![SU2 reference and evolving DIOL-FNO design with pressure fields and the drag objective history](data/convergence_gifs/DIOL-FNO_NACA.gif)

[NACA experiment details](script/NACA/README.md)
