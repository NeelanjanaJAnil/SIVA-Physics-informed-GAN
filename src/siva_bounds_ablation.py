"""
Like-for-like generator bounds ablation for Fixed-IC SIVA-GAN (5 seeds: 42..46).

Compares Fixed-IC SIVA under:
  1. Narrow code bounds: fn in [19.0, 22.0] Hz, zeta in [0.005, 0.050]
  2. Wide paper bounds:  fn in [18.0, 23.0] Hz, zeta in [0.005, 0.060]

Demonstrates that fixed finite-difference initial conditions saturate whichever
upper damping bound is configured (0.0496 under 0.050; 0.0588 under 0.060).
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from siva_fitted_ic_ablation import load_baseline_taps, eval_tap_rmse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_CSV = os.path.join(BASE_DIR, "files", "siva_bounds_ablation_results.csv")


def simulate_sdof(fn, zeta, a0, adot0, t_t):
    wn = 2.0 * np.pi * fn
    wd = wn * torch.sqrt(torch.clamp(1.0 - zeta**2, min=1e-4))
    decay = torch.exp(-zeta * wn * t_t)
    return decay * (a0 * torch.cos(wd * t_t) + ((adot0 + zeta * wn * a0) / wd) * torch.sin(wd * t_t))


class ParameterGenerator(nn.Module):
    def __init__(self, fn_lo, fn_hi, z_lo, z_hi, z_dim=8):
        super().__init__()
        self.fn_lo = fn_lo
        self.fn_span = fn_hi - fn_lo
        self.z_lo = z_lo
        self.z_span = z_hi - z_lo
        self.net = nn.Sequential(
            nn.Linear(z_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 2),
        )

    def forward(self, z):
        raw = self.net(z)
        fn = self.fn_lo + self.fn_span * torch.sigmoid(raw[:, 0])
        zeta = self.z_lo + self.z_span * torch.sigmoid(raw[:, 1])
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
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.fc(self.conv(x).view(x.size(0), -1))


def run_config(taps, fn_bounds, zeta_bounds, label, seeds=(42, 43, 44, 45, 46)):
    t_vec, a_tr = taps[0]
    _, a_val = taps[1]
    _, a_t3 = taps[2]
    _, a_t4 = taps[3]

    N = len(t_vec)
    dt = float(np.mean(np.diff(t_vec)))
    t_tensor = torch.tensor(t_vec, dtype=torch.float32)

    y_tr_norm = torch.tensor(a_tr, dtype=torch.float32) / np.max(np.abs(a_tr))
    y_val_norm = torch.tensor(a_val, dtype=torch.float32) / np.max(np.abs(a_val))
    a0_tr, adot0_tr = y_tr_norm[0].item(), ((y_tr_norm[1] - y_tr_norm[0]) / dt).item()
    a0_val, adot0_val = y_val_norm[0].item(), ((y_val_norm[1] - y_val_norm[0]) / dt).item()
    real_tr_batch = y_tr_norm.repeat(16, 1).unsqueeze(1)

    rows = []
    print(f"\n=== {label}: fn in {fn_bounds} Hz, zeta in {zeta_bounds} ===")
    for s in seeds:
        torch.manual_seed(s)
        np.random.seed(s)
        G = ParameterGenerator(fn_bounds[0], fn_bounds[1], zeta_bounds[0], zeta_bounds[1])
        D = TimeSeriesDiscriminator(N)
        opt_G = optim.Adam(G.parameters(), lr=8e-4, betas=(0.5, 0.999))
        opt_D = optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
        bce = nn.BCELoss()
        mse = nn.MSELoss()

        ld_end, lp_end = 0.0, 0.0
        for _ in range(300):
            opt_D.zero_grad()
            fn_g, z_g = G(torch.randn(16, 8))
            fakes = torch.stack(
                [simulate_sdof(fn_g[b], z_g[b], a0_tr, adot0_tr, t_tensor) for b in range(16)]
            ).unsqueeze(1)
            loss_D = bce(D(real_tr_batch), torch.full((16, 1), 0.9)) + bce(
                D(fakes.detach()), torch.full((16, 1), 0.1)
            )
            loss_D.backward()
            opt_D.step()

            opt_G.zero_grad()
            fn_g, z_g = G(torch.randn(16, 8))
            sim_tr = torch.stack(
                [simulate_sdof(fn_g[b], z_g[b], a0_tr, adot0_tr, t_tensor) for b in range(16)]
            ).unsqueeze(1)
            sim_val = torch.stack(
                [simulate_sdof(fn_g[b], z_g[b], a0_val, adot0_val, t_tensor) for b in range(16)]
            ).unsqueeze(1)
            loss_G = bce(D(sim_val), torch.full((16, 1), 0.9)) + 10.0 * mse(sim_tr, real_tr_batch)
            loss_G.backward()
            opt_G.step()
            ld_end, lp_end = loss_D.item(), loss_G.item()

        with torch.no_grad():
            fn_mc, z_mc = G(torch.randn(2000, 8))
            fn_m = fn_mc.mean().item()
            z_m = z_mc.mean().item()

        p2, s2 = eval_tap_rmse(fn_m, z_m, t_vec, a_val)
        p3, s3 = eval_tap_rmse(fn_m, z_m, t_vec, a_t3)
        p4, s4 = eval_tap_rmse(fn_m, z_m, t_vec, a_t4)
        mean_p = 0.5 * (p3 + p4)
        mean_s = 0.5 * (s3 + s4)

        rows.append(
            dict(
                config=label,
                fn_bounds=f"{fn_bounds[0]}-{fn_bounds[1]}",
                zeta_bounds=f"{zeta_bounds[0]}-{zeta_bounds[1]}",
                seed=s,
                fn_Hz=fn_m,
                zeta=z_m,
                tap2_proj=p2,
                tap2_strict=s2,
                tap3_proj=p3,
                tap3_strict=s3,
                tap4_proj=p4,
                tap4_strict=s4,
                test_mean_proj=mean_p,
                test_mean_strict=mean_s,
                final_LD=ld_end,
                final_LP=lp_end,
            )
        )
        print(
            f"Seed {s}: fn={fn_m:.3f} Hz, zeta={z_m:.5f} | "
            f"Tap2={p2:.2f}/{s2:.2f} | Tap3={p3:.2f}/{s3:.2f} | Tap4={p4:.2f}/{s4:.2f} | "
            f"Mean={mean_p:.2f}/{mean_s:.2f} | LD={ld_end:.3f}, LP={lp_end:.3f}"
        )

    df_cfg = pd.DataFrame(rows)
    print(
        f"5-seed summary ({label}): "
        f"fn={df_cfg['fn_Hz'].mean():.2f} +/- {df_cfg['fn_Hz'].std(ddof=1):.2f} Hz, "
        f"zeta={df_cfg['zeta'].mean():.4f} +/- {df_cfg['zeta'].std(ddof=1):.4f} | "
        f"Test Proj={df_cfg['test_mean_proj'].mean():.2f} +/- {df_cfg['test_mean_proj'].std(ddof=1):.2f}, "
        f"Strict={df_cfg['test_mean_strict'].mean():.2f} +/- {df_cfg['test_mean_strict'].std(ddof=1):.2f} | "
        f"LD={df_cfg['final_LD'].mean():.3f}, LP={df_cfg['final_LP'].mean():.3f}"
    )
    return df_cfg


def main():
    taps = load_baseline_taps(blank_s=0.05)
    df_narrow = run_config(taps, (19.0, 22.0), (0.005, 0.050), "fixed_ic_narrow")
    df_wide = run_config(taps, (18.0, 23.0), (0.005, 0.060), "fixed_ic_wide")

    all_df = pd.concat([df_narrow, df_wide], ignore_index=True).round(5)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    all_df.to_csv(OUT_CSV, index=False)
    print(f"\n[SAVED] {OUT_CSV}")


if __name__ == "__main__":
    main()
