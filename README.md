# Fractional-order financial chaos: bifurcation topology, empirical boundaries, and event-triggered synchronization

Code, data and results that reproduce the figures and tables of

> Yanzi Liu, Jiachi Tong, Min Shi. *Bifurcation topology, empirical boundaries, and dynamic event-triggered adaptive synchronization of fractional-order financial chaotic systems.* Manuscript under review.

## Contents

| Folder | What it holds |
|---|---|
| `src/` | Fractional solvers (full-memory predictor–corrector and Grünwald–Letnikov), the financial system, controllers, empirical diagnostics, plotting style |
| `experiments/` | `exp*.py` compute the results; `plot_*.py` draw the figures from `results/` |
| `configs/` | Parameters and random seeds used by the experiments |
| `data/raw/` | Official World Bank WDI, FRED and BIS series as downloaded, with `SHA256SUMS.txt` |
| `data/processed/` | Cleaned quarterly and annual panels used in Section 4 |
| `results/` | Saved outputs (JSON / NPZ / CSV) of every experiment |
| `figures/` | Figures generated from `results/` |

## Requirements

Python 3.9 or later.

```bash
pip install -r requirements.txt
```

The results were produced with Python 3.9.6, numpy 2.0.2, scipy 1.13.1, pandas 2.3.3, matplotlib 3.9.4, sympy 1.14.0 and mpmath 1.3.0.

## Reproducing the figures

All figures can be redrawn from the saved results in about 25 seconds:

```bash
python3 experiments/plot_phase1_verification.py
python3 experiments/plot_phase2_dynamics.py
python3 experiments/plot_phase3_economics.py
python3 experiments/plot_phase4_empirical.py
python3 experiments/plot_phase5_control.py
```

## Re-running the experiments

Each script writes its output to `results/`. Run them from the repository root, in this order. All of them take about 8 minutes in total on a laptop, most of it in `exp02_phase2_numerical_dynamics.py`.

```bash
python3 experiments/exp01_phase1_symbolic_and_numerical_verification.py
python3 experiments/exp02_phase2_analytical_theory.py
python3 experiments/exp02_phase2_numerical_dynamics.py
python3 experiments/exp02_phase2_refinement.py
python3 experiments/exp03_phase3_mechanism_audit.py
python3 experiments/exp03_phase3_bifurcation_scans.py
python3 experiments/exp04_phase4_identifiability.py
python3 experiments/exp04_phase4_empirical_dynamics.py
python3 experiments/exp04_phase4_forecasting.py
python3 experiments/exp05_phase5_ablation.py
python3 experiments/exp05_phase5_historical_replays.py
python3 experiments/exp05_phase5_mc_and_pareto.py
python3 experiments/exp05_phase5_sensitivity_grid.py
python3 experiments/exp05_phase5_equilibrium_exploratory.py
```

`experiments/download_and_clean_phase4_data.py` downloads the macroeconomic series again from the official APIs and rebuilds `data/processed/`. It is not needed to reproduce the paper, since the downloaded files are included; newer downloads may contain revised or extended observations.

## Figure map

| Paper | File in `figures/` |
|---|---|
| Fig. 1 | `fig_p2_01_analytical_bc_plane_and_reentrance.pdf` |
| Fig. 2 | `fig_p2_02_bifurcation_lyapunov_and_2d_phase.pdf` |
| Fig. 3 | `fig_p2_03_attractors_poincare_and_basins.pdf` |
| Fig. 4 | `fig_p3_01_structural_and_accelerator_audit.pdf` |
| Fig. 5 | `fig_p4_02_controls_iaaft_and_saving_hac.pdf` |
| Fig. 6 | `fig_p1_03_dual_bound_conservatism.pdf` |
| Fig. 7 | `fig_p5_01_fair_ablation_and_stress.pdf` |
| Fig. 8 | `fig_p5_02_historical_shock_replays.pdf` |
| Fig. 9 | `fig_p5_03_mc200_nonzeno_and_pareto.pdf` |
| Fig. 10 | `fig_p5_04_equilibrium_stabilization.pdf` |
| Fig. S1 | `fig_p1_01_solver_and_counterexamples.pdf` |
| Fig. S2 | `fig_p1_02_v1_lyapunov_and_nonzeno.pdf` |
| Fig. S3 | `fig_p3_02_memory_gph_scarring_and_sync_app.pdf` |
| Fig. S4 | `fig_p4_01_data_and_identifiability.pdf` |
| Fig. S5 | `fig_p4_03_fair_2x2_forecast_benchmark.pdf` |
| Fig. S6 | `fig_p2_04_solver_and_short_memory_reliability.pdf` |

## Data sources

The macroeconomic series were downloaded on 2026-11-29 from the World Bank World Development Indicators API, FRED (Federal Reserve Bank of St. Louis) and the BIS statistics API. `data/DATA_PROVENANCE.md` lists every series, its span and its checksum. They are redistributed here only so the results can be reproduced; they remain subject to the terms of their original providers, which should be cited when the data are reused.

## License

The code is released under the MIT License (see `LICENSE`). The data in `data/raw/` keep the licenses of their original providers.
