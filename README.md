# SIVA-Physics-informed-GAN
Physics-Informed Generative Adversarial Network (PI-GAN) and cyber-physical testbed for structural system identification. Embeds differentiable SDOF dynamics with an MPU-6050 DAQ, shock-blanking signal processing, and Bayesian uncertainty quantification.
# SIVA: Physics-Informed Generative Adversarial Network for Structural System Identification

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![MATLAB](https://img.shields.io/badge/MATLAB-R2022b%2B-orange.svg)](https://www.mathworks.com/products/matlab.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Amrita Vishwa Vidyapeetham | Department of Mechanical Engineering**  
> Physical experimental validation, differentiable SDOF dynamics, and Bayesian uncertainty quantification for operational structural health monitoring.

---

## 📌 Overview

**SIVA (System Identification via Validation and Adaptation)** addresses a core limitation of conventional modal analysis: traditional methods assume idealized laboratory conditions and fail to provide uncertainty bounds when structural dynamics change under varying operational loads. 

This repository provides the complete cyber-physical implementation of SIVA, integrating:
1. **Physical Instrumentation**: An instrumented 6061-T6 aluminum cantilever testbed equipped with an MPU-6050 accelerometer and Arduino acquisition streaming at 100 Hz.
2. **Signal Hygiene**: A 50 ms shock-blanking algorithm that bypasses non-linear contact impact shock and extracts pure linear decay.
3. **Physics-Informed GAN (PI-GAN)**: A PyTorch generative framework embedding an analytical single-degree-of-freedom (SDOF) differential equation solver directly into the generator, matched against a 1D-CNN discriminator.
4. **Bayesian Uncertainty Quantification (UQ)**: 2,000-sample Monte Carlo posterior distributions for natural frequency ($f_n$) and damping ratio ($\zeta$).
5. **Cross-Condition Generalization**: Strict validation across an 8-dataset cascade (varying tip masses from 0g to 200g, shortened beam lengths, and controlled drop heights).

---

## 🔬 System Architecture

```
                       ┌───────────────────────────────┐
                       │  Latent Noise z ~ N(0, I)     │
                       └──────────────┬────────────────┘
                                      │
                                      ▼
                       ┌───────────────────────────────┐
                       │   MLP Generator P(z)          │
                       │   Linear(8->64->64->2)        │
                       └──────────────┬────────────────┘
                                      │  Outputs: [f_n, zeta]
                                      ▼
                       ┌───────────────────────────────┐
                       │ Differentiable Physics Layer  │
                       │ SDOF Homogeneous Free Decay   │
                       │ a~(t) = exp(-z*wn*t)*(A*cos...)│
                       └──────────────┬────────────────┘
                                      │ Synthesized Waveform a~(t)
                                      ▼
┌─────────────────────────┐    ┌───────────────────────────────┐
│ Physical Sensor Signal  ├───►│ 1D-CNN Discriminator D(x)     ├──► Adversarial Loss
│ (MPU-6050 @ 100 Hz)     │    │ Conv1D -> LeakyReLU -> Linear │    & SIVA Decision
└─────────────────────────┘    └───────────────────────────────┘
```

---

## 📊 Key Results

| Metric | Nominal Prior Model | SIVA Identified / Updated | Improvement / Status |
| :--- | :--- | :--- | :--- |
| **Identified Natural Frequency ($f_n$)** | 20.52 Hz (Bare Theory) | **19.26 ± 0.15 Hz** (Fixed IC) / **20.60 Hz** (Fitted IC) | High precision across 5 seeds |
| **Identified Damping Ratio ($\zeta$)** | 0.0200 (Nominal) | **0.0496 ± 0.0001** (or 0.0152 unclipped) | Verified logarithmic decay |
| **Held-Out Test RMSE (Taps 3 & 4)** | 6.31 m/s² (Zero-Predictor) | **4.44 – 4.49 m/s²** | **~29.5% – 42.7% error reduction** |
| **Mass Generalization Error (50g–200g)** | N/A | **1.2% – 5.2%** | **Meets IEEE/LNCS criteria (≤ 5.0%)** |
| **Excitation Linearity ($R^2$)** | N/A | **0.992** | Modal invariance verified at 20.39 Hz |

---

## 📈 Paper Publication Figures

All 5 core figures from the submitted conference manuscript are reproduced in `figures/`:

- **Figure 1**: Impact Amplitude Linearity & Modal Invariance across 4 force regimes (`fig1_linearity.png`)
- **Figure 2**: Multi-Panel Stacked Normalized Spectra across 0g–200g Mass Cascade (`fig2_mass_stacked_multipanel.png`)
- **Figure 3 / 4**: Standardized Free-Fall Drop Kinematics, Shock Blanking, and SDOF Identification (`fig_freefall_drop_study.png`)
- **Figure 5**: SIVA 3-Way Split Generalization, Adversarial Convergence, and 2,000-sample Posterior UQ (`fig5_siva_pytorch_validation.png`)

---

## 📁 Repository Structure

```
SIVA_MATLAB/
├── data/                                 # 10 Real Physical Experimental Datasets
│   ├── exp_baseline_data.csv             # Baseline cantilever (0g added mass, 4 taps)
│   ├── exp_mass_50g_data.csv             # Added 50g tip mass
│   ├── exp_mass_100g_data.csv            # Added 100g tip mass
│   ├── exp_mass_150g_data.csv            # Added 150g tip mass
│   ├── exp_mass_200g_data.csv            # Added 200g tip mass
│   ├── exp_length_25cm_data.csv          # Shortened vibrating length (25.2 cm)
│   ├── freefall_drop_50g_5cm.csv         # Standardized 5cm drop (50g mass)
│   ├── freefall_drop_100g_5cm.csv        # Standardized 5cm drop (100g mass)
│   ├── freefall_drop_150g_5cm.csv        # Standardized 5cm drop (150g mass)
│   └── freefall_drop_200g_5cm.csv        # Standardized 5cm drop (200g mass)
│
├── figures/                              # Publication Figures (PNG @ 300 DPI & Vector PDF)
│   ├── fig1_linearity.png / .pdf
│   ├── fig2_mass_stacked_multipanel.png / .pdf
│   ├── fig_freefall_drop_study.png / .pdf
│   ├── fig5_siva_pytorch_validation.png / .pdf
│   └── hardware_setup.png
│
├── src/                                  # Source Code (MATLAB & Python)
│   ├── run_siva_hybrid_pipeline.py       # Primary PyTorch SIVA 3-way split pipeline
│   ├── siva_pytorch_model.py             # SIVA GAN adversarial training & UQ generator
│   ├── scratch_siva_fitted_ic.py         # Initial-condition ablation study
│   ├── run_all_paper_studies.m           # Master MATLAB orchestrator (Studies 1, 2, 3, 4)
│   ├── run_freefall_drop_study.m         # Free-fall impact kinematics & SDOF solver
│   ├── generate_multi_panel_mass_study.m # Standalone Fig 2 mass study generator
│   ├── generate_tap_overlay.m            # Modal invariance tap overlay generator
│   │
│   ├── acquisition/                      # Serial DAQ & CSV ingestion routines
│   ├── arduino/                          # Firmware (.ino) for Arduino Uno
│   ├── calibration/                      # HX711 and MPU-6050 calibration routines
│   ├── config/                           # Theoretical beam parameters & thresholds
│   ├── dynamics/                         # SDOF analytical definitions & custom RK4 solver
│   ├── identification/                   # Unclipped FFT & modal parameter extraction
│   ├── preprocessing/                    # Zero-phase Butterworth filters & detrending
│   ├── robustness/                       # Monte Carlo noise & sampling rate analysis
│   ├── siva/                             # Core SIVA state machine & adaptation logic
│   ├── theory/                           # Euler-Bernoulli beam mechanics
│   ├── validation/                       # RMSE, MAE, & modal phase projection
│   └── visualization/                    # Diagnostic & spectral plotting suite
│
└── README.md                             # Project documentation
```

---

## 🚀 Quick Start

### 1. Prerequisites

- **Python**: Python 3.10+ with `torch`, `numpy`, `scipy`, `pandas`, `matplotlib`
- **MATLAB**: R2022b or later (Base MATLAB; custom RK4 eliminates the need for Control System Toolbox)
- **Hardware (Optional for replay)**: Arduino Uno, MPU-6050, 6061-T6 Aluminum Cantilever ($302 \times 28 \times 4\text{ mm}$)

Install Python dependencies:
```bash
pip install torch numpy scipy pandas matplotlib
```

### 2. Run the PyTorch SIVA-GAN Pipeline
To execute the multi-seed hybrid training, test generalization, and reproduce **Figure 5**:
```bash
cd SIVA_MATLAB/src
python run_siva_hybrid_pipeline.py
```

### 3. Run the MATLAB Solvers
Open MATLAB, navigate to `SIVA_MATLAB/src/`, and execute:
```matlab
% Run all experimental paper studies (Studies 1 to 4)
run_all_paper_studies

% Run the standardized freefall drop investigation (Figure 4)
run_freefall_drop_study

% Generate the 5-panel stacked mass study (Figure 2)
generate_multi_panel_mass_study
```

---

## 👥 Authors & Acknowledgments

- **Neelanjana J Anil** & SIVA Research Team
- **Department of Mechanical Engineering, Amrita Vishwa Vidyapeetham**
- Special thanks to faculty mentors and the Amrita Center for Wireless Networks & Applications (WNA) for structural monitoring guidance.

---

## 📄 License
This project is licensed under the [MIT License](LICENSE).
