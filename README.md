# Derivative-Informed Operator Learning

This repository trains Fourier neural operators (FNOs) on two problems. The nonlinear reaction–diffusion (NRD) experiment recovers a log-diffusivity field from sparse observations. The NACA0012 experiment minimizes drag subject to aerodynamic and geometric constraints. Both use simulator outputs at correlated inputs to supervise directional derivatives.

## Current methods

For two Ornstein–Uhlenbeck neighbors, set $q_t=\sqrt{(1+e^{-2t})/2}$. Rescale the midpoint about the prior mean by $1/q_t$. The endpoint difference used as the direction keeps its original scale.

| Experiment | Model | Derivative evaluation |
| --- | --- | --- |
| [NRD](script/NRD/README.md) | `diol` | Rescaled midpoint of two zero-mean Gaussian fields |
| [NACA](script/NACA/README.md) | `diol_dt` | Transport the rescaled latent midpoint and apply $D\mathcal T$ to the latent difference |
| NACA | `diol` | Rescale the physical midpoint about the baseline airfoil and use the geometry difference |
| Both | `output` | FNO trained on output labels only |

**Every NACA figure uses `diol_dt` for DIOL-FNO.** The full CSV tables also include the physical-space variant for comparison. The two DIOL variants share the same pressure labels.

## Setup

Run the following commands in PowerShell from the repository root. Use Python 3.12 and a CUDA-capable GPU for the full training runs.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

NRD uses a triangular finite-element solver implemented with NumPy and SciPy. NACA data generation, design verification and pressure-field reconstruction require SU2, a case configuration and a matching mesh. The [NACA guide](script/NACA/README.md) lists the external inputs.

## Reproduce the figures

The commands below assume completed local runs. Training data, checkpoints and solver outputs are stored under `data/` and are not bundled with the source code. For new runs follow the [NRD](script/NRD/README.md) or [NACA](script/NACA/README.md) guide.

```powershell
python -m script.NRD.run_reference_experiment --verify-only
python -m script.NRD.plot_results --visualization-sample --seed 123
python -m script.NRD.plot_results --test-errors
python -m script.NRD.plot_results --inversion --scale 2

python -m script.NACA.run_experiment --verify-only
python -m script.NACA.plot_results --visualization-sample
python -m script.NACA.plot_results --test-error
python -m script.NACA.plot_results --optimization
python -m script.NACA.plot_results
```

Both problems store DIOL-FNO data and models in `data/<problem>/data/m3_t2p5e-3_val512_test512_d1e-3/` and write plots to its `figures/` subdirectory. Each problem keeps its FNO data and weights in `data/<problem>/data/fno/`. The [NRD guide](script/NRD/README.md) also covers selecting sensitivity experiments with `--M` and `--t`.

The [NACA guide](script/NACA/README.md) describes how `diol` and `diol_dt` share the same pressure labels and keep separate weights in `training/`. Plots use `diol_dt` for DIOL-FNO. The airfoil comparison also uses the direct SU2 reference under `reference_su2_8starts/`. Missing pressure fields are reconstructed by replaying the selected designs in SU2.

## Experimental design

The main experiments use $M=3$ neighbors, $t=0.0025$, five initializations per method and four training budgets. Each group provides three labeled outputs and three pairwise differences. The sampling base requires no simulator evaluation. Training budgets count successful simulator labels. Output-only FNO uses independent groups in NRD and a separate scrambled Sobol design in NACA. The two DIOL variants share a validation set. Output-only FNO uses an independent validation set. All methods use the same 512 test centers within each problem.

NRD uses a spatial $L^2$ norm and NACA uses surface-weighted $L^1$ errors for pressure and directional derivatives. Finite-difference references include truncation and solver errors. In NACA, the ensemble spread describes disagreement among the five fitted models. SU2 verifies all eight search endpoints per method and budget. The selected design has the lowest verified drag among the feasible candidates that pass the solver quality checks.
