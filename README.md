# SIVA: Physics-Informed GAN for Structural System Identification

Experimental implementation and benchmark of System Identification via Validation and Adaptation (SIVA) on an instrumented 6061-T6 aluminum cantilever beam, combining PyTorch physics-informed adversarial identification with MATLAB modal analysis and Arduino MPU-6050 acquisition.

## Overview

Conventional modal identification often relies on idealized lab assumptions and returns point estimates without uncertainty bounds when structural mass or stiffness changes under operating conditions. This repository implements an end-to-end cyber-physical SIVA pipeline:

- **Physical testbed and DAQ:** 6061-T6 aluminum cantilever beam (`302 x 28 x 4 mm`) instrumented with an MPU-6050 accelerometer (`+/-16g`, `2048 LSB/g`) polled by an Arduino Uno at 100 Hz.
- **Signal conditioning:** Zero-phase 4th-order Butterworth low-pass filtering (45 Hz cutoff) and a 50 ms post-impact shock-blanking window to exclude contact transients and isolate linear free decay.
- **Physics-informed GAN (PyTorch):** An MLP parameter generator mapping latent noise `z ~ N(0, I)` to natural frequency (`f_n`) and damping ratio (`zeta`), passed through an analytical differentiable SDOF homogeneous free-decay layer and evaluated by a 1D-CNN discriminator.
- **Uncertainty quantification:** 2,000-sample Monte Carlo posterior evaluation across 5 independent random seeds (`42..46`).
- **Experimental coverage:** 10 physical datasets spanning 4 impact amplitudes on the baseline beam, tip-mass additions (`0g` to `200g`), a shortened span (`25.2 cm`), and controlled 5 cm free-fall drops (`50g` to `200g`).

## Pipeline Architecture

1. Latent vector `z ~ N(0, I_8)` enters the MLP generator (`8 -> 64 -> 64 -> 2`), producing bounded physical parameters `[f_n, zeta]`:
   - Fixed-IC pipeline (`src/run_siva_hybrid_pipeline.py`): `f_n in [19.0, 22.0] Hz`, `zeta in [0.005, 0.050]`.
   - Fitted-IC ablation (`src/siva_fitted_ic_ablation.py`): `f_n in [18.0, 23.0] Hz`, `zeta in [0.005, 0.060]`.
2. A differentiable SDOF free-decay simulator synthesizes the acceleration response `a_sim(t)` over the 0.70 s post-blanking window.
3. A 1D-CNN discriminator (`Conv1d(1, 16) -> Conv1d(16, 32) -> FC`) compares synthesized trajectories against real MPU-6050 validation segments.
4. The generator optimizes a composite objective combining training-set MSE with adversarial validation loss (`gamma = 10.0`).

## Summary of Experimental Results

| Metric | Nominal / Baseline | SIVA Identified | Notes |
| :--- | :--- | :--- | :--- |
| Natural frequency (`f_n`) | 20.52 Hz (Rayleigh theory with 46 g tip fixture) | 19.26 +/- 0.15 Hz (fixed IC) / 20.60 +/- 0.01 Hz (fitted IC) | 5-seed average (`42..46`); empirical bare baseline 20.37 +/- 0.17 Hz |
| Damping ratio (`zeta`) | 0.0300 (nominal prior) / 0.017 +/- 0.006 (log-dec) | 0.0496 +/- 0.0001 (fixed IC) / 0.0218 +/- 0.0009 (fitted IC) | Fixed-IC collapse saturates the upper bound (0.0588 under a 0.060 cap) |
| Held-out test RMSE (Taps 3 & 4) | 6.31 m/s^2 (zero predictor) / 4.43 m/s^2 (LS proj.) | 4.50 +/- 0.10 m/s^2 (fixed IC proj.) / 4.47 +/- 0.03 m/s^2 (fitted IC proj.) | Strict forward RMSE: 6.34 +/- 0.01 (fixed IC), 7.48 +/- 0.06 (fitted IC), 7.48 (LS) |
| Tip-mass scaling error (0g - 200g) | Rayleigh single-mode prediction | 0.6% - 8.0% across 0g, 50g, 100g, 150g, 200g | Measured `f_n`: 20.40 -> 10.45 Hz (-48.8%) |
| Bare-beam tap invariance | 4 impact levels (-35.4 to -148.2 m/s^2) | 20.37 +/- 0.17 Hz (1.9% total shift across 4.2x force range) | Zero-crossing mean: 20.20 +/- 0.58 Hz |

## Figures

All manuscript figures are stored in `figures/` (300 DPI PNG and vector PDF):

- `hardware_setup.png` - Cantilever testbed and sensor instrumentation
- `fig1_linearity.png` / `.pdf` - Time-synchronized 4-tap impact linearity and unclipped FFT spectra
- `fig2_mass_stacked_multipanel.png` / `.pdf` - Stacked normalized spectra and frequency shift across 0g-200g tip mass
- `fig_freefall_drop_study.png` / `.pdf` - Free-fall 5 cm drop kinematics, free-decay extraction, and SDOF modeling
- `fig5_siva_pytorch_validation.png` / `.pdf` - 3-way split adversarial convergence, posterior distribution, and held-out residuals

## Repository Structure

```text
SIVA_MATLAB/
|-- data/                                 # 10 experimental CSV datasets
|   |-- exp_baseline_data.csv             # Baseline beam (0g added mass, 4 taps)
|   |-- exp_mass_50g_data.csv             # +50g tip mass
|   |-- exp_mass_100g_data.csv            # +100g tip mass
|   |-- exp_mass_150g_data.csv            # +150g tip mass
|   |-- exp_mass_200g_data.csv            # +200g tip mass
|   |-- exp_length_25cm_data.csv          # Shortened beam length (25.2 cm)
|   |-- freefall_drop_50g_5cm.csv         # 5 cm drop (50g)
|   |-- freefall_drop_100g_5cm.csv        # 5 cm drop (100g)
|   |-- freefall_drop_150g_5cm.csv        # 5 cm drop (150g)
|   `-- freefall_drop_200g_5cm.csv        # 5 cm drop (200g)
|
|-- figures/                              # Paper figures (PNG + PDF)
|   |-- hardware_setup.png
|   |-- fig1_linearity.png / .pdf
|   |-- fig2_mass_stacked_multipanel.png / .pdf
|   |-- fig_freefall_drop_study.png / .pdf
|   `-- fig5_siva_pytorch_validation.png / .pdf
|
|-- files/                                # Sensitivity sweep outputs
|   `-- blanking_sweep_results.csv        # 30-100 ms blanking sensitivity table
|
|-- src/                                  # Python, MATLAB, and Arduino code
|   |-- run_siva_hybrid_pipeline.py       # 5-seed 3-way split SIVA benchmark (Fig. 5)
|   |-- siva_fitted_ic_ablation.py        # 5-seed fitted initial-condition ablation study
|   |-- blanking_sweep.py                 # 30-100 ms post-impact blanking sensitivity sweep
|   |-- run_all_paper_studies.m           # MATLAB runner for Studies 1-4
|   |-- run_freefall_drop_study.m         # MATLAB free-fall kinematics and SDOF study
|   |-- generate_multi_panel_mass_study.m # Standalone Fig. 2 generator
|   |-- generate_tap_overlay.m            # Normalized 4-tap spectral overlay
|   |-- acquisition/                      # Serial DAQ and CSV ingestion
|   |-- arduino/                          # Arduino Uno MPU-6050 firmware (.ino)
|   |-- calibration/                      # HX711 and MPU-6050 calibration utilities
|   |-- config/                           # Beam geometry and filter configuration
|   |-- dynamics/                         # SDOF model and custom RK4 integrator
|   |-- identification/                   # Frequency-domain parameter estimation
|   |-- preprocessing/                    # Butterworth filtering and detrending
|   |-- robustness/                       # Noise, uncertainty, and sampling sweeps
|   |-- siva/                             # Validation, mismatch detection, updating
|   |-- theory/                           # Euler-Bernoulli analytical calculations
|   |-- validation/                       # RMSE, MAE, and modal phase projection
|   `-- visualization/                    # Unclipped FFT and diagnostic plots
|
`-- README.md
```

## Quick Start

### Prerequisites

- **Python 3.10+** with `torch`, `numpy`, `scipy`, `pandas`, `matplotlib`
- **MATLAB R2022b+** (base MATLAB; custom RK4 avoids Control System Toolbox dependency)

```bash
pip install torch numpy scipy pandas matplotlib
```

### Run Python SIVA Scripts

```bash
cd src
python run_siva_hybrid_pipeline.py
python siva_fitted_ic_ablation.py
python blanking_sweep.py
```

### Run MATLAB Analysis Scripts

In MATLAB, change into `src/` and run:

```matlab
run_all_paper_studies
run_freefall_drop_study
generate_multi_panel_mass_study
```

## License

MIT License
