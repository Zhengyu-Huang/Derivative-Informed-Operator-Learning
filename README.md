# Derivative-Informed Operator Learning

This repository trains Fourier neural operators (FNOs) on two problems. The nonlinear reaction–diffusion (NRD) experiment recovers a log-diffusivity field from sparse observations. The NACA0012 experiment minimizes drag subject to aerodynamic and geometric constraints. Both use simulator outputs at correlated inputs to supervise directional derivatives.

## Current methods


**Every NACA figure uses `diol_dt` for DIOL-FNO.** The full CSV tables also include the physical-space variant for comparison. The two DIOL variants share the same pressure labels.


## Nonlinear reaction diffusion problem

The commands below assume completed local runs. Training data, checkpoints and solver outputs are stored under `data/` and are not bundled with the source code. For new runs follow the [NRD](script/NRD/README.md) or.

## Transonic airfoil optimization

 [NACA](script/NACA/README.md) guide

