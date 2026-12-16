"""
Ablation study comparing fixed vs. least-squares fitted initial conditions
for SDOF modal identification on baseline cantilever tap data.
"""

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
import torch
import torch.nn as nn
import torch.optim as optim

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_file1 = os.path.join(BASE_DIR, 'data', 'exp_baseline_data.csv')
df1 = pd.read_csv(data_file1)
t1 = df1['time_seconds'].values
a1 = df1['acceleration_mps2'].values

fs = 100.0
b, a_coeff = butter(4, 45.0 / (fs / 2.0), btype='low')
a1_filt = filtfilt(b, a_coeff, a1 - np.mean(a1))

search_ranges1 = [(1.2, 1.8), (2.7, 3.3)]
taps = []
for k, (ta, tb) in enumerate(search_ranges1):
    mask = (t1 >= ta) & (t1 <= tb)
    idx_peak = np.argmax(np.abs(a1_filt[mask]))
    t_peak = t1[mask][idx_peak]
    dec_mask = (t1 >= t_peak + 0.05) & (t1 <= t_peak + 0.75)
    t_dec = t1[dec_mask] - (t_peak + 0.05)
    a_dec = a1_filt[dec_mask] - np.mean(a1_filt[dec_mask])
    taps.append((t_dec[:70], a_dec[:70]))

t_vec, tap1 = taps[0]
_, tap2 = taps[1]
N = 70
t_torch = torch.tensor(t_vec, dtype=torch.float32)
y_tr = torch.tensor(tap1, dtype=torch.float32)
y_val = torch.tensor(tap2, dtype=torch.float32)

class GeneratorFittedIC(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 2),
            nn.Sigmoid()
        )
    def forward(self, z):
        raw = self.net(z)
        fn = 18.0 + 5.0 * raw[:, 0]
        zeta = 0.005 + 0.055 * raw[:, 1]
        return fn, zeta

def synthesize_fitted(fn, zeta, y_target, t_vec):
    wn = 2 * np.pi * fn
    wd = wn * torch.sqrt(torch.clamp(1.0 - zeta**2, min=1e-4))
    decay = torch.exp(-zeta * wn * t_vec)
    phi1 = decay * torch.cos(wd * t_vec)
    phi2 = decay * torch.sin(wd * t_vec)
    Phi = torch.stack([phi1, phi2], dim=1) # (N, 2)
    # LSTSQ: (Phi^T Phi)^-1 Phi^T y
    C = torch.linalg.lstsq(Phi, y_target.unsqueeze(1)).solution # (2, 1)
    y_pred = Phi @ C
    return y_pred.squeeze(1), C

# Direct MSE optimization with fitted ICs
fn_param = nn.Parameter(torch.tensor(20.0))
zeta_param = nn.Parameter(torch.tensor(0.03))
opt = optim.Adam([fn_param, zeta_param], lr=0.01)

for epoch in range(500):
    opt.zero_grad()
    wn = 2 * np.pi * fn_param
    wd = wn * torch.sqrt(torch.clamp(1.0 - zeta_param**2, min=1e-4))
    decay = torch.exp(-zeta_param * wn * t_torch)
    phi1 = decay * torch.cos(wd * t_torch)
    phi2 = decay * torch.sin(wd * t_torch)
    Phi = torch.stack([phi1, phi2], dim=1)
    C = torch.linalg.lstsq(Phi, y_tr.unsqueeze(1)).solution
    pred = (Phi @ C).squeeze(1)
    loss = torch.mean((pred - y_tr)**2)
    loss.backward()
    opt.step()

print(f"Direct MSE with fitted ICs: fn = {fn_param.item():.3f} Hz, zeta = {zeta_param.item():.4f}, loss = {loss.item():.5f}")

# Train SIVA GAN with fitted ICs across seeds
for seed in [42, 43, 44]:
    torch.manual_seed(seed)
    gen = GeneratorFittedIC()
    disc = nn.Sequential(
        nn.Conv1d(1, 16, kernel_size=5, stride=1, padding=2),
        nn.LeakyReLU(0.2),
        nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
        nn.LeakyReLU(0.2),
        nn.Flatten(),
        nn.Linear(32 * 35, 64),
        nn.LeakyReLU(0.2),
        nn.Linear(64, 1),
        nn.Sigmoid()
    )

    opt_G = optim.Adam(gen.parameters(), lr=8e-4, betas=(0.5, 0.999))
    opt_D = optim.Adam(disc.parameters(), lr=2e-4, betas=(0.5, 0.999))
    bce = nn.BCELoss()

    gamma = 10.0
    for epoch in range(300):
        z = torch.randn(16, 8)
        fn, zeta = gen(z)
        
        # Train D
        opt_D.zero_grad()
        real_sample = y_tr.unsqueeze(0).unsqueeze(0).repeat(16, 1, 1)
        out_real = disc(real_sample)
        loss_real = bce(out_real, torch.full_like(out_real, 0.9))
        
        fake_waves = []
        for i in range(16):
            pred_i, _ = synthesize_fitted(fn[i], zeta[i], y_tr, t_torch)
            fake_waves.append(pred_i)
        fake_waves = torch.stack(fake_waves).unsqueeze(1)
        
        out_fake = disc(fake_waves.detach())
        loss_fake = bce(out_fake, torch.full_like(out_fake, 0.1))
        loss_D = loss_real + loss_fake
        loss_D.backward()
        opt_D.step()
        
        # Train G
        opt_G.zero_grad()
        val_waves = []
        for i in range(16):
            pred_v, _ = synthesize_fitted(fn[i], zeta[i], y_val, t_torch)
            val_waves.append(pred_v)
        val_waves = torch.stack(val_waves).unsqueeze(1)
        
        out_val = disc(val_waves)
        loss_adv = bce(out_val, torch.full_like(out_val, 0.9))
        
        mse = torch.mean((fake_waves.squeeze(1) - y_tr.unsqueeze(0))**2)
        loss_G = loss_adv + gamma * mse
        loss_G.backward()
        opt_G.step()

    with torch.no_grad():
        z_eval = torch.randn(2000, 8)
        fn_mc, zeta_mc = gen(z_eval)
        print(f"Seed {seed} SIVA with fitted ICs: fn = {fn_mc.mean().item():.3f} +/- {fn_mc.std().item():.3f} Hz, zeta = {zeta_mc.mean().item():.4f} +/- {zeta_mc.std().item():.4f}")
