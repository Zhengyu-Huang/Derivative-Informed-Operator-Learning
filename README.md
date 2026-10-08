# Derivative-Informed Operator Learning

This repository contains the reusable one-dimensional FNO in `src/fno1d.py` and a reproducible NACA0012 comparison in `script/NACA/`. The experiment trains output-only FNOs and three-point **Derivative-Informed Operator Learning (DIOL)** FNOs with equal numbers of SU2 pressure labels. The NACA-specific generation, training, evaluation, optimization, and plotting code stays in `script/NACA/`; `src/` has no NACA-specific code.

The repository contains a **recipe, not precomputed results**. Starting from an empty `data/NACA/data/`, the workflow selects 24,576 accepted local triples from a fixed plan of at most 32,768 training candidates, independently generates validation and test triples, derives x1/x2/x4/x8 subsets, trains five seeds for each method and scale (40 FNOs), evaluates those ensembles, searches with a three-standard-deviation drag-risk objective from eight starts per group (zero plus seven fixed Sobol points), verifies only the frozen selected candidates with SU2, and plots the new results. No historical datasets, weights, or reports are required or treated as results of this run. Exact numerical outcomes depend on the SU2 case, mesh, installed software, and hardware.

See the [Chinese NACA walkthrough](script/NACA/README.md) for the commands, data selection and split rules, training losses, checkpoint layout, search constraints, and interpretation of failed SU2 verifications.

The [NRD experiment](script/NRD/README.md) adds the nonlinear diffusion–reaction inverse problem from section 6.2 of [Yao et al., arXiv v2 (March 15, 2026)](https://arxiv.org/pdf/2512.14086v2#page=27). It uses a native NumPy/SciPy triangular P1 solver on 64 cells per axis, a full 4,225-degree-of-freedom Gaussian parameter field on 65×65 nodes, 100 point observations, and the spatial L² output metric. The fixed truth has a low-diffusivity arc, a high-diffusivity square, and a medium-diffusivity background. As requested, their log-diffusivity values are the nominal integers −4, +2, and −2 shown in the v2 figure. The solver, restartable OU data generation, PDE reference MAP objective, FNO/DIOL-FNO training, ensemble evaluation, and surrogate MAP comparison are implemented. See the [NRD README](script/NRD/README.md) for provenance, reconstruction assumptions, data generation and subset commands, and a Figure 3-style visualization from one prior sample. NRD shares the NACA Python environment and requires no additional packages.

The NRD **x1 experiment is complete**: five seeds per arm (10 models, 500 epochs each), five-member ensemble tests, eight-start surrogate MAP, selected-only PDE verification, and figures. The next run uses **x0.5**, with the first 512 DIOL triples or 1,536 FNO centers: `python -m script.NRD.run_experiment --config script/NRD/configs/training_nrd_x0_5.json --scales 0.5 --compare-with-scales 1 --device cuda --map-device cuda`. This trains 10 new models and compares their training curves, test errors and MAP results with the preserved x1 baseline. x2/x4/x8 await a later decision. Training follows NACA's three-edge midpoint JVP protocol with per-sample relative finite-element L² errors in place of relative L¹ errors. The half-size configuration changes only the available scale; architecture, seeds, 500 epochs, validation/test data and batch sizes stay fixed, giving 32 optimizer steps per epoch instead of x1's 64. Results use separate cohort paths documented in the NRD README. The default command without `--scales` still describes the complete four-scale experiment; it is not the active queue. Checkpoints and stage records support resuming an interrupted run; pipeline availability does not imply that x0.5 has finished.

The NRD triple dataset uses 24,576 training and 512 validation OU triples at `t=0.00125`, plus 64 symmetric test triples at `t=0.005`. Run `python -m script.NRD.generate_data --triples --generate --workers 4` to generate or resume it, and `python -m script.NRD.generate_data --verify --data-dir data/NRD/data --output data/NRD/checks/triples_verification.json` to audit the completed dataset without PDE solves. Add `--dry-run` to preview the verification paths. Generation, nested subsets, shared scale utilities, and independent dataset verification are consolidated in `generate_data.py` and `data_utility.py`. Its entry point is `data/NRD/data/triples_manifest.json`; the existing inverse observations retain their separate records.

To plot the source, one random prior field, and its PDE state with observation locations, run `python -m script.NRD.plot_results --visualization_sample` in the shared environment. It performs one forward solve and writes `data/NRD/figures/visualization_sample.png`, `.svg`, and `.json`; it does not generate a training dataset. Use `--seed` to choose another sample; the default uses the configured seed and independent random stream 50.

## Layout

| Path | Role |
| --- | --- |
| `src/fno1d.py` | Reusable FNO architecture. |
| `src/fno2d.py` | Reusable two-dimensional FNO with JVP and double-precision support. |
| `script/NACA/generate_data.py` | Restartable SU2 generation for training, validation, and test triples. |
| `script/NACA/data_utility.py` | Generation helpers and deterministic equal-label subset extraction. |
| `script/NACA/train_fno.py`, `train_utility.py` | Single-model or serial 40-model training and shared losses. |
| `script/NACA/evaluate_ensembles.py` | Test accuracy of the newly trained five-member ensembles. |
| `script/NACA/optimize_risk.py` | Surrogate-only risk search, global freeze, and selected-only SU2 verification. |
| `script/NACA/plot_results.py` | Figures and CSVs from this run's evaluation and verification artifacts. |
| `data/NACA/config.input.json` | Versioned physical, data, model, and training protocol. |
| `data/NACA/data/` | Locally generated data, checkpoints, metrics, and searches; ignored by Git. |
| `data/NACA/figures/` | Rendered NACA figures and CSV tables. |
| `script/NRD/fem_solver.py` | Nonlinear triangular P1 FEM with discrete tangent and adjoint. |
| `script/NRD/data_utility.py`, `generate_data.py` | Full FE Gaussian prior, observations, deterministic OU triples, restartable parallel generation, shared scale utilities, nested subsets, and independent dataset audit via `--verify`. |
| `script/NRD/optimize_risk.py` | Standard PDE/surrogate MAP with Gaussian prior, Newton-CG, eight fixed initial fields including zero, candidate freeze, selected-only PDE verification, and restart checks. |
| `script/NRD/train_fno.py`, `train_utility.py` | Single-model or serial 40-model FNO/DIOL-FNO training from authenticated subsets, relative FE L² losses, and checkpoint recovery. |
| `script/NRD/evaluate_ensembles.py` | State/JVP relative L² errors of five-member mean predictions and sample prediction disagreement on authenticated test subsets. |
| `script/NRD/run_experiment.py` | Resumable training, evaluation, MAP, verification, and plotting pipeline. |
| `script/NRD/plot_results.py` | Sample and four-panel inversion figures, training curves, test errors, and MAP comparisons. |
| `script/NRD/configs/paper_nrd.json` | NRD physical protocol, parameter provenance, and planned equal-label comparison. |
| `script/NRD/configs/nrd_triples.json` | Frozen training, validation, and symmetric test triple construction and counts. |
| `script/NRD/configs/training_nrd.json` | Current NACA-aligned training and MAP comparison protocol. |
| `script/NRD/configs/training_nrd_x0_5.json` | Half-size scale with the otherwise unchanged training protocol. |
| `data/NRD/` | Local NRD outputs; ignored by Git. |

## Requirements

Python 3.12, the packages in `requirements.txt`, and enough storage and compute for many SU2 evaluations and 40 five-hundred-epoch FNO fits are needed for a full run. A CUDA-capable GPU is recommended. SU2 8.5.0's `SU2_CFD` and `SU2_DEF`, its NACA0012 optimization case configuration, and the matching mesh are external inputs; they are **not** bundled in this repository. The `.cfg` and `.su2` are case/mesh files, not files in SU2's binary directory. The generator records hashes of these inputs so reruns cannot silently mix them.

On Windows PowerShell, from this repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The full generation, training, evaluation, optimization, and plotting commands are in [script/NACA/README.md](script/NACA/README.md).

## Experimental limits

The comparison equalizes *training pressure-label counts*, not the distribution of input locations: DIOL uses correlated local triples, while the output-only arm uses one accepted center per triple. The arms share some center labels. Quality-based rejection can disrupt exact Sobol balance. The ensemble standard deviation measures disagreement across five fitted models, not a calibrated confidence interval. SU2 is used only after all eight group searches and selected candidates are frozen; a failed verification remains a failure and is not replaced by a new candidate. The best candidate in each finite eight-start search is not a certified global optimum.
