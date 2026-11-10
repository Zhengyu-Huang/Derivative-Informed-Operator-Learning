# Derivative-Informed Operator Learning

This repository contains the reusable one-dimensional FNO in `src/fno1d.py` and a reproducible NACA0012 comparison in `script/NACA/`. The experiment trains output-only FNOs and both chord and DT variants of three-neighbor **Derivative-Informed Operator Learning (DIOL)** FNOs (`M=3`, OU time `t=0.0025`, no training base input) with equal numbers of SU2 pressure labels. The NACA-specific generation, training, evaluation, optimization, and plotting code stays in `script/NACA/`; `src/` has no NACA-specific code.

The repository contains a **recipe, not precomputed results**. Starting from an empty `data/NACA/data/m3_t2p5e-3/`, the workflow selects 8,192 accepted three-neighbor groups from at most 16,384 DIOL candidates and 24,576 independent FNO single points from at most 32,768 candidates, independently generates the original validation and test triples, derives x1/x2/x4/x8 subsets, trains five seeds for each method and scale (60 FNOs), evaluates those ensembles, and searches with a three-standard-deviation drag-risk objective from eight starts per group (zero plus seven fixed Sobol points). After freezing all searches, it verifies all 96 endpoints with SU2 and selects the lowest true drag among the quality-passing, physically feasible candidates in each group. A group with no feasible candidate retains that status and missing selected values. No historical datasets, weights, or reports are required or treated as results of this run. Exact numerical outcomes depend on the SU2 case, mesh, installed software, and hardware.

See the [Chinese NACA walkthrough](script/NACA/README.md) for the commands, data selection and split rules, training losses, checkpoint layout, search constraints, and interpretation of failed SU2 verifications.

The [NRD experiment](script/NRD/README.md) adds the nonlinear diffusion–reaction inverse problem from section 6.2 of [Yao et al., arXiv v2 (March 15, 2026)](https://arxiv.org/pdf/2512.14086v2#page=27). It uses a native NumPy/SciPy triangular P1 solver on 64 cells per axis, a full 4,225-degree-of-freedom Gaussian parameter field on 65×65 nodes, 100 point observations, and the spatial L² output metric. The fixed truth has a low-diffusivity arc, a high-diffusivity square, and a medium-diffusivity background. As requested, their log-diffusivity values are the nominal integers −4, +2, and −2 shown in the v2 figure. The solver, restartable OU data generation, PDE reference MAP objective, FNO/DIOL-FNO training, ensemble evaluation, and surrogate MAP comparison are implemented. See the [NRD README](script/NRD/README.md) for provenance, reconstruction assumptions, data generation and subset commands, and a Figure 3-style visualization from one prior sample. NRD shares the NACA Python environment and requires no additional packages.

The current NRD training protocol uses **three OU neighbors with no training base input (`M=3`, `t=0.0025`)**. DIOL uses all three neighbor states and all three midpoint JVP edges; output-only FNO uses the first neighbor from each of `3N` independent groups. The four scales x0.25/x0.5/x1/x2 retain equal per-arm label budgets of 768/1,536/3,072/6,144, five seeds and 500 epochs. Losses remain per-sample relative finite-element L². Since the FE Gaussian prior map is linear, chord and DT midpoint constructions coincide. New data and results use `data/NRD/data/m3_t2p5e-3/`; previous base-plus-two experiments remain historical results and are not reused as this cohort's training data or models. Updating the protocol does not launch an experiment.

The NRD dataset contains 24,576 training groups of three neighbors at `t=0.0025`. Validation retains 512 base-plus-two OU triples at `t=0.00125`, and testing retains 64 symmetric triples at `t=0.005`. The base used to construct a training group is never sent to the PDE solver or included among its three training endpoints. Run `python -m script.NRD.generate_data --triples --generate --workers 4` to generate or resume the new cohort, and `python -m script.NRD.generate_data --verify --data-dir data/NRD/data/m3_t2p5e-3 --output data/NRD/checks/m3_t2p5e-3_verification.json` to audit it without PDE solves. Add `--dry-run` to preview the plan. Generation, nested subsets, shared scale utilities, and independent verification are implemented in `generate_data.py` and `data_utility.py`; the new manifest is `data/NRD/data/m3_t2p5e-3/triples_manifest.json`.

To plot the source, one random prior field, and its PDE state with observation locations, run `python -m script.NRD.plot_results --visualization_sample` in the shared environment. It performs one forward solve and writes `data/NRD/figures/visualization_sample.png`, `.svg`, and `.json`; it does not generate a training dataset. Use `--seed` to choose another sample; the default uses the configured seed and independent random stream 50.

## Layout

| Path | Role |
| --- | --- |
| `src/fno1d.py` | Reusable FNO architecture. |
| `src/fno2d.py` | Reusable two-dimensional FNO with JVP and double-precision support. |
| `script/NACA/generate_data.py` | Restartable SU2 generation for three-neighbor training groups, independent FNO points, and original validation/test triples. |
| `script/NACA/data_utility.py` | Generation helpers and deterministic equal-label subset extraction. |
| `script/NACA/train_fno.py`, `train_utility.py` | Single-model or serial 60-model training and shared losses. |
| `script/NACA/evaluate_ensembles.py` | Test accuracy of the newly trained five-member ensembles. |
| `script/NACA/optimize_risk.py` | Surrogate-only risk search and global freeze. |
| `script/NACA/verify_all_candidates.py` | SU2 verification of all 96 endpoints and minimum true feasible drag selection. |
| `script/NACA/plot_results.py` | Sample, test-error, and selected airfoil/pressure figures, plus optimization metrics. |
| `data/NACA/config.input.json` | Versioned physical, data, model, and training protocol. |
| `data/NACA/data/m3_t2p5e-3/` | Current no-base data, checkpoints, metrics, searches, and true-candidate selection; ignored by Git. |
| `data/NACA/data/m3_t2p5e-3/figures/` | Test-error and selected airfoil/pressure figures and CSV tables. |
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

Python 3.12, the packages in `requirements.txt`, and enough storage and compute for many SU2 evaluations and 60 five-hundred-epoch FNO fits are needed for a full run. A CUDA-capable GPU is recommended. SU2 8.5.0's `SU2_CFD` and `SU2_DEF`, its NACA0012 optimization case configuration, and the matching mesh are external inputs; they are **not** bundled in this repository. The `.cfg` and `.su2` are case/mesh files, not files in SU2's binary directory. The generator records hashes of these inputs so reruns cannot silently mix them.

On Windows PowerShell, from this repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The full generation, training, evaluation, optimization, and plotting commands are in [script/NACA/README.md](script/NACA/README.md). NACA generation, subset extraction, training, evaluation, search, and plotting defaults point to `data/NACA/data/m3_t2p5e-3/`. The controller produces test-error figures and finishes with all-candidate SU2 verification. Run `python -m script.NACA.plot_results --optimization` separately once a direct-SU2 optimization reference is available in `reference_su2_8starts/` (or set `--reference-root`). It compares that reference with the x8 DIOL-DT selection from `selection_all_candidates_su2/selection_report.json`: a 2-by-2 layout shows the baseline and selected airfoils, surface Cp, and two true SU2 pressure fields. Missing volume-pressure caches are filled by replaying the two selected designs with SU2. The figures and optimization metrics CSV files are written to `figures/`, including metrics for all twelve neural-operator groups.

## Experimental limits

The comparison equalizes *training pressure-label counts*, not the distribution of input locations: DIOL uses three correlated OU neighbors of a sampling-only base, while the output-only arm uses independently sampled Sobol points. No base pressure label is generated for DIOL training, and the arms share no training labels. Validation retains base-plus-two OU triples at t=0.00125; testing retains centered triples at t=0.005. Quality-based rejection can disrupt exact Sobol balance. The ensemble standard deviation measures disagreement across five fitted models, not a calibrated confidence interval. Optimization verification uses SU2 only after all twelve group searches and their 96 endpoints are frozen. Every endpoint is verified, regardless of optimizer convergence or proxy feasibility, and each group's final choice is the lowest true feasible drag among quality-passing candidates. Failed quality checks and infeasible results remain recorded; no extra search endpoint is generated to replace them. The best candidate in each finite eight-start search is not a certified global optimum.
