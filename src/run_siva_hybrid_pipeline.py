# ==============================================================================
# SIVA HYBRID PIPELINE: PyTorch Adversarial System Identification
# Amrita Vishwa Vidyapeetham | Mechanical & AI Engineering
# ==============================================================================
# This script executes the SIVA framework on experimental cantilever beam data:
# 1. 3-Way Data Split:
#    - Training set: Tap 1 (-50.2 m/s^2)
#    - Adversarial validation adaptation: Tap 2 (-35.4 m/s^2)
#    - Untouched held-out test set: Tap 3 (-91.3 m/s^2) & Tap 4 (-148.2 m/s^2)
# 2. 5 Independent Random Seeds (seeds 42, 43, 44, 45, 46)
# 3. Monte Carlo Uncertainty Quantification (2,000 realizations per seed)
# 4. Out-of-Distribution stress test and preprocessing confound evaluation
# ==============================================================================

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from scipy.optimize import curve_fit
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(BASE_DIR, 'data', 'exp_baseline_data.csv')
FIG_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# 1. Load and Preprocess Physical Bare-Beam Tap Data
df = pd.read_csv(DATA_FILE)
t = df['time_seconds'].values
a = df['acceleration_mps2'].values

# Zero-phase low-pass Butterworth filter (45 Hz cutoff at fs = 100 Hz)
fs = 100.0
b, a_coeff = butter(4, 45.0 / (fs / 2.0), btype='low')
a_filt = filtfilt(b, a_coeff, a - np.mean(a))

search_ranges = [(1.2, 1.8), (2.7, 3.3), (4.5, 5.1), (6.4, 7.0)]
taps = []
for k, (t1, t2) in enumerate(search_ranges):
    mask = (t >= t1) & (t <= t2)
    idx_peak = np.argmax(np.abs(a_filt[mask]))
    t_peak = t[mask][idx_peak]
    dec_mask = (t >= t_peak + 0.05) & (t <= t_peak + 0.75)
    t_dec = t[dec_mask] - (t_peak + 0.05)
    a_dec = a_filt[dec_mask] - np.mean(a_filt[dec_mask])
    taps.append((t_dec[:70], a_dec[:70]))

t_vec, a_tr  = taps[0]  # Tap 1: Train
_, a_val     = taps[1]  # Tap 2: Validation (adversarial adaptation)
_, a_test3   = taps[2]  # Tap 3: Test (Held-out)
_, a_test4   = taps[3]  # Tap 4: Test (Held-out)

N = len(t_vec)
dt = np.mean(np.diff(t_vec))
t_tensor = torch.tensor(t_vec, dtype=torch.float32)

# 2. Physics-Based SDOF Forward Simulator
def simulate_sdof(fn, zeta, a0, adot0, t_t):
    wn = 2.0 * np.pi * fn
    wd = wn * torch.sqrt(torch.clamp(1.0 - zeta**2, min=1e-4))
    decay = torch.exp(-zeta * wn * t_t)
    C1 = a0
    C2 = (adot0 + zeta * wn * a0) / wd
    return decay * (C1 * torch.cos(wd * t_t) + C2 * torch.sin(wd * t_t))

# 3. SIVA Neural Networks
class ParameterGenerator(nn.Module):
    def __init__(self, z_dim=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 2)
        )
    def forward(self, z):
        raw = self.net(z)
        fn = 19.0 + 3.0 * torch.sigmoid(raw[:, 0])      # 19.0 to 22.0 Hz
        zeta = 0.005 + 0.045 * torch.sigmoid(raw[:, 1]) # 0.005 to 0.050
        return fn, zeta

class TimeSeriesDiscriminator(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, stride=1, padding=2),
            nn.LeakyReLU(0.2),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2),
        )
        self.fc = nn.Sequential(
            nn.Linear(32 * (length // 2), 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        f = self.conv(x).view(x.size(0), -1)
        return self.fc(f)

# Metric functions
def eval_metrics(fn_val, zeta_val, a_target):
    wn = 2 * np.pi * fn_val
    wd = wn * np.sqrt(max(1e-4, 1.0 - zeta_val**2))
    decay = np.exp(-zeta_val * wn * t_vec)
    Phi = np.column_stack([decay * np.cos(wd * t_vec), decay * np.sin(wd * t_vec)])
    coeffs = np.linalg.lstsq(Phi, a_target, rcond=None)[0]
    fit_proj = Phi @ coeffs
    rmse_proj = np.sqrt(np.mean((a_target - fit_proj)**2))
    
    a0 = a_target[0]
    adot0 = (a_target[1] - a_target[0]) / dt
    C1 = a0
    C2 = (adot0 + zeta_val * wn * a0) / wd
    fit_strict = decay * (C1 * np.cos(wd * t_vec) + C2 * np.sin(wd * t_vec))
    rmse_strict = np.sqrt(np.mean((a_target - fit_strict)**2))
    
    peak_val = np.max(np.abs(a_target))
    nrmse_proj = (rmse_proj / peak_val) * 100.0
    nrmse_strict = (rmse_strict / peak_val) * 100.0
    return rmse_proj, nrmse_proj, rmse_strict, nrmse_strict, fit_proj, fit_strict

# 4. Multi-Seed Training Pipeline
seeds = [42, 43, 44, 45, 46]
seed_stats = []

print("[TRAINING] Executing 5-Seed SIVA Training (3-Way Partition)...")
for s in seeds:
    torch.manual_seed(s)
    np.random.seed(s)
    
    y_tr_norm = torch.tensor(a_tr, dtype=torch.float32) / np.max(np.abs(a_tr))
    y_val_norm = torch.tensor(a_val, dtype=torch.float32) / np.max(np.abs(a_val))
    a0_tr, adot0_tr = y_tr_norm[0].item(), ((y_tr_norm[1] - y_tr_norm[0]) / dt).item()
    a0_val, adot0_val = y_val_norm[0].item(), ((y_val_norm[1] - y_val_norm[0]) / dt).item()
    
    G = ParameterGenerator(8)
    D = TimeSeriesDiscriminator(N)
    opt_G = optim.Adam(G.parameters(), lr=8e-4, betas=(0.5, 0.999))
    opt_D = optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    bce = nn.BCELoss()
    mse = nn.MSELoss()
    
    real_tr_batch = y_tr_norm.repeat(16, 1).unsqueeze(1)
    
    hist_d, hist_g = [], []
    for ep in range(1, 301):
        opt_D.zero_grad()
        z = torch.randn(16, 8)
        fn_g, zeta_g = G(z)
        fakes = torch.stack([simulate_sdof(fn_g[b], zeta_g[b], a0_tr, adot0_tr, t_tensor) for b in range(16)]).unsqueeze(1)
        loss_D = bce(D(real_tr_batch), torch.full((16, 1), 0.9)) + bce(D(fakes.detach()), torch.full((16, 1), 0.1))
        loss_D.backward()
        opt_D.step()
        
        opt_G.zero_grad()
        z = torch.randn(16, 8)
        fn_g, zeta_g = G(z)
        sim_tr  = torch.stack([simulate_sdof(fn_g[b], zeta_g[b], a0_tr, adot0_tr, t_tensor) for b in range(16)]).unsqueeze(1)
        sim_val = torch.stack([simulate_sdof(fn_g[b], zeta_g[b], a0_val, adot0_val, t_tensor) for b in range(16)]).unsqueeze(1)
        loss_G = bce(D(sim_val), torch.full((16, 1), 0.9)) + 10.0 * mse(sim_tr, real_tr_batch)
        loss_G.backward()
        opt_G.step()
        
        hist_d.append(loss_D.item())
        hist_g.append(loss_G.item())
        
    with torch.no_grad():
        z_mc = torch.randn(2000, 8)
        fn_mc, zeta_mc = G(z_mc)
        fn_m = fn_mc.mean().item()
        zeta_m = zeta_mc.mean().item()
        
    r_val = eval_metrics(fn_m, zeta_m, a_val)
    r_t3  = eval_metrics(fn_m, zeta_m, a_test3)
    r_t4  = eval_metrics(fn_m, zeta_m, a_test4)
    
    mean_test_p = (r_t3[0] + r_t4[0]) / 2.0
    mean_test_s = (r_t3[2] + r_t4[2]) / 2.0
    
    seed_stats.append({
        'seed': s, 'fn': fn_m, 'zeta': zeta_m,
        'val_p': r_val[0], 'val_s': r_val[2],
        't3_p': r_t3[0], 't3_s': r_t3[2],
        't4_p': r_t4[0], 't4_s': r_t4[2],
        'test_p': mean_test_p, 'test_s': mean_test_s,
        'G': G, 'D': D, 'fn_mc': fn_mc.numpy(), 'hist_d': hist_d, 'hist_g': hist_g,
        'fit_t3_p': r_t3[4], 'fit_t3_s': r_t3[5]
    })

df_seeds = pd.DataFrame([{k: v for k, v in d.items() if not k.startswith(('G', 'D', 'fn_mc', 'hist', 'fit'))} for d in seed_stats])
fn_mean = df_seeds['fn'].mean()
fn_sd   = df_seeds['fn'].std()
zeta_mean = df_seeds['zeta'].mean()
zeta_sd   = df_seeds['zeta'].std()
test_p_mean = df_seeds['test_p'].mean()
test_p_sd   = df_seeds['test_p'].std()
test_s_mean = df_seeds['test_s'].mean()
test_s_sd   = df_seeds['test_s'].std()

print("\n================ HYBRID SIVA 5-SEED RESULTS ================")
print(f"Identified fn:       {fn_mean:.2f} +/- {fn_sd:.2f} Hz")
print(f"Identified zeta:     {zeta_mean:.4f} +/- {zeta_sd:.4f}")
print(f"Mean Test RMSE:      {test_p_mean:.2f} +/- {test_p_sd:.2f} m/s^2 (Projection)")
print(f"Mean Test RMSE:      {test_s_mean:.2f} +/- {test_s_sd:.2f} m/s^2 (Strict)")
print("=============================================================")

# 5. Run fitted-IC ablation (real 2,000-sample generator MC distribution)
from siva_fitted_ic_ablation import run_fitted_ic_ablation
fitted_summary = run_fitted_ic_ablation(seeds=seeds, verbose=False)
fn_mc_fitted = fitted_summary['seed_results'][0]['fn_mc']
fitted_fn_mean = fitted_summary['fn_mean']
fitted_zeta_mean = fitted_summary['zeta_mean']
fitted_test_p = fitted_summary['test_p_mean']
ls_test_p = fitted_summary['ls_test_p']
zero_pred_test = 0.5 * (np.sqrt(np.mean(a_test3**2)) + np.sqrt(np.mean(a_test4**2)))

# 6. Generate validation summary figure
s42 = seed_stats[0]
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10, 7.5), facecolor='w')

# (a) Adversarial Loss History
ax1.plot(s42['hist_d'], color='#e74c3c', lw=1.6, label=r'Discriminator $\mathcal{L}_D$')
ax1.plot(s42['hist_g'], color='#2980b9', lw=1.6, label=r'Generator $\mathcal{L}_P$')
ax1.set_title('(a) Adversarial Loss History (Stable Training)', fontsize=11, fontweight='bold')
ax1.set_xlabel('Training Epoch', fontsize=10, fontweight='bold')
ax1.set_ylabel('Loss', fontsize=10, fontweight='bold')
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(loc='upper right', fontsize=9)
ax1.set_xlim([0, 300])

# (b) Parameter Generator Distribution
ax2.hist(s42['fn_mc'], bins=35, density=True, color='#3498db', alpha=0.55, edgecolor='#2980b9', label='Fixed ICs (SIVA Standard)')
ax2.hist(fn_mc_fitted, bins=25, density=True, color='#2ecc71', alpha=0.65, edgecolor='#27ae60', label='Fitted ICs (Ablation Fix)')

ax2.axvline(fn_mean, color='#2c3e50', lw=1.8, ls='-', label=f'Fixed: $f_n = {fn_mean:.2f}$ Hz')
ax2.axvline(fitted_fn_mean, color='#16a085', lw=1.8, ls='-', label=f'Fitted: $f_n = {fitted_fn_mean:.2f}$ Hz')
ax2.axvline(20.37, color='#e74c3c', lw=1.8, ls='--', label='Empirical $f_n = 20.37$ Hz')
ax2.axvline(20.52, color='#8e44ad', lw=1.8, ls=':', label='Theoretical $f_{n0} = 20.52$ Hz')
ax2.set_title('(b) Parameter Generator Distribution (2,000 MC Samples)', fontsize=11, fontweight='bold')
ax2.set_xlabel('Natural Frequency $f_n$ (Hz)', fontsize=10, fontweight='bold')
ax2.set_ylabel('Probability Density', fontsize=10, fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.legend(loc='upper left', fontsize=7.5)

# (c) Held-out Test Generalization (Tap 3: 91.3 m/s^2)
ax3.plot(t_vec, a_test3, 'k-', lw=1.3, label='Physical Test Strike (Tap 3: 91.3 m/s$^2$)')
ax3.plot(t_vec, s42['fit_t3_p'], 'b--', lw=1.4, label=f'SIVA Model (Proj, $f_n = {fn_mean:.2f}$ Hz)')
ax3.set_title('(c) Generalization on Held-Out Test Strike (Tap 3, Untouched)', fontsize=11, fontweight='bold')
ax3.set_xlabel('Post-Blanking Time (seconds)', fontsize=10, fontweight='bold')
ax3.set_ylabel('Acceleration (m/s$^2$)', fontsize=10, fontweight='bold')
ax3.grid(True, linestyle='--', alpha=0.6)
ax3.legend(loc='upper right', fontsize=8.5)
ax3.set_xlim([0, 0.70])

# (d) Dynamic Residual on Held-Out Test Strike
res_t3 = a_test3 - s42['fit_t3_p']
ax4.plot(t_vec, res_t3, color='#e74c3c', lw=1.2, label='Dynamic Residual $a(t) - \\tilde{a}(t)$')
ax4.axhline(0, color='k', lw=0.8, ls='--')
ax4.set_title('(d) Dynamic Residual on Untouched Held-Out Test Set', fontsize=11, fontweight='bold')
ax4.set_xlabel('Post-Blanking Time (seconds)', fontsize=10, fontweight='bold')
ax4.set_ylabel('Residual (m/s$^2$)', fontsize=10, fontweight='bold')
ax4.grid(True, linestyle='--', alpha=0.6)
ax4.legend(loc='upper right', fontsize=8.5)
ax4.set_xlim([0, 0.70])

summary_text = (
    f"SIVA 3-WAY SPLIT BENCHMARK\n"
    f"------------------------------------\n"
    f"Train (Tap 1):  -50.2 m/s^2\n"
    f"Val   (Tap 2):  -35.4 m/s^2 (Adversarial)\n"
    f"Test  (Tap 3):  -91.3 m/s^2 (Held-out)\n"
    f"Test  (Tap 4): -148.2 m/s^2 (Held-out)\n"
    f"Fixed ICs:   fn={fn_mean:.2f} Hz, z={zeta_mean:.4f}\n"
    f"Fitted ICs:  fn={fitted_fn_mean:.2f} Hz, z={fitted_zeta_mean:.4f}\n"
    f"Test RMSE:   {fitted_test_p:.2f} m/s^2 (LS {ls_test_p:.2f})\n"
    f"Zero-Pred:   {zero_pred_test:.2f} m/s^2"
)
ax4.text(0.04, 0.08, summary_text, transform=ax4.transAxes, fontsize=7.5, family='monospace',
         bbox=dict(boxstyle='round,pad=0.5', facecolor='#f8f9fa', edgecolor='#adb5bd', lw=1.0))

for ax in [ax1, ax2, ax3, ax4]:
    ax.tick_params(colors='k', labelsize=9)
    for spine in ax.spines.values():
        spine.set_color('k')
        spine.set_linewidth(0.8)

plt.tight_layout()
out_png = os.path.join(FIG_DIR, 'fig5_siva_pytorch_validation.png')
out_pdf = os.path.join(FIG_DIR, 'fig5_siva_pytorch_validation.pdf')
plt.savefig(out_png, dpi=300, bbox_inches='tight')
plt.savefig(out_pdf, bbox_inches='tight')
print(f"[SAVED] Validation figure saved to: {out_png}")
