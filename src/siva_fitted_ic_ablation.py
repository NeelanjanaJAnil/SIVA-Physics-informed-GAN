"""
Ablation study comparing direct MSE optimization and SIVA-GAN with
least-squares fitted initial conditions on baseline cantilever tap data.

Generator bounds: fn in [18.0, 23.0] Hz, zeta in [0.005, 0.060].
Seeds: 42..46 (5 independent runs, matching Table IV of the paper).
"""

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
import torch
import torch.nn as nn
import torch.optim as optim

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(BASE_DIR, "data", "exp_baseline_data.csv")


def load_baseline_taps(csv_path=DATA_FILE, blank_s=0.05):
    df = pd.read_csv(csv_path)
    t = df["time_seconds"].values
    a = df["acceleration_mps2"].values

    fs = 100.0
    b, a_coeff = butter(4, 45.0 / (fs / 2.0), btype="low")
    a_filt = filtfilt(b, a_coeff, a - np.mean(a))

    search_ranges = [(1.2, 1.8), (2.7, 3.3), (4.5, 5.1), (6.4, 7.0)]
    taps = []
    for ta, tb in search_ranges:
        mask = (t >= ta) & (t <= tb)
        idx_peak = np.argmax(np.abs(a_filt[mask]))
        t_peak = t[mask][idx_peak]
        dec_mask = (t >= t_peak + blank_s) & (t <= t_peak + blank_s + 0.70)
        t_dec = t[dec_mask] - (t_peak + blank_s)
        a_dec = a_filt[dec_mask] - np.mean(a_filt[dec_mask])
        taps.append((t_dec[:70], a_dec[:70]))
    return taps


class GeneratorFittedIC(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 2),
            nn.Sigmoid(),
        )

    def forward(self, z):
        raw = self.net(z)
        fn = 18.0 + 5.0 * raw[:, 0]       # [18.0, 23.0] Hz
        zeta = 0.005 + 0.055 * raw[:, 1]  # [0.005, 0.060]
        return fn, zeta


def synthesize_fitted(fn, zeta, y_target, t_vec):
    wn = 2.0 * np.pi * fn
    wd = wn * torch.sqrt(torch.clamp(1.0 - zeta**2, min=1e-4))
    decay = torch.exp(-zeta * wn * t_vec)
    phi1 = decay * torch.cos(wd * t_vec)
    phi2 = decay * torch.sin(wd * t_vec)
    Phi = torch.stack([phi1, phi2], dim=1)  # (N, 2)
    C = torch.linalg.lstsq(Phi, y_target.unsqueeze(1)).solution  # (2, 1)
    y_pred = Phi @ C
    return y_pred.squeeze(1), C


def eval_tap_rmse(fn_val, zeta_val, t_vec, a_target):
    dt = np.mean(np.diff(t_vec))
    wn = 2.0 * np.pi * fn_val
    wd = wn * np.sqrt(max(1e-4, 1.0 - zeta_val**2))
    decay = np.exp(-zeta_val * wn * t_vec)
    Phi = np.column_stack([decay * np.cos(wd * t_vec), decay * np.sin(wd * t_vec)])
    coeffs = np.linalg.lstsq(Phi, a_target, rcond=None)[0]
    rmse_proj = float(np.sqrt(np.mean((a_target - Phi @ coeffs) ** 2)))

    a0 = a_target[0]
    adot0 = (a_target[1] - a_target[0]) / dt
    fit_strict = decay * (
        a0 * np.cos(wd * t_vec) + ((adot0 + zeta_val * wn * a0) / wd) * np.sin(wd * t_vec)
    )
    rmse_strict = float(np.sqrt(np.mean((a_target - fit_strict) ** 2)))
    return rmse_proj, rmse_strict


def run_fitted_ic_ablation(seeds=(42, 43, 44, 45, 46), blank_s=0.05, verbose=True):
    taps = load_baseline_taps(DATA_FILE, blank_s=blank_s)
    t_vec, tap1 = taps[0]
    _, tap2 = taps[1]
    _, tap3 = taps[2]
    _, tap4 = taps[3]

    t_torch = torch.tensor(t_vec, dtype=torch.float32)
    y_tr = torch.tensor(tap1, dtype=torch.float32)
    y_val = torch.tensor(tap2, dtype=torch.float32)

    # Direct MSE optimization with fitted ICs (classical LS reference)
    fn_param = nn.Parameter(torch.tensor(20.0))
    zeta_param = nn.Parameter(torch.tensor(0.03))
    opt = optim.Adam([fn_param, zeta_param], lr=0.01)

    for _ in range(500):
        opt.zero_grad()
        pred, _ = synthesize_fitted(fn_param, zeta_param, y_tr, t_torch)
        loss = torch.mean((pred - y_tr) ** 2)
        loss.backward()
        opt.step()

    ls_fn = float(fn_param.item())
    ls_zeta = float(zeta_param.item())
    ls_t3_p, ls_t3_s = eval_tap_rmse(ls_fn, ls_zeta, t_vec, tap3)
    ls_t4_p, ls_t4_s = eval_tap_rmse(ls_fn, ls_zeta, t_vec, tap4)
    ls_test_p = 0.5 * (ls_t3_p + ls_t4_p)
    ls_test_s = 0.5 * (ls_t3_s + ls_t4_s)

    if verbose:
        print(
            f"Direct MSE with fitted ICs: fn = {ls_fn:.3f} Hz, "
            f"zeta = {ls_zeta:.4f}, loss = {loss.item():.5f}, "
            f"Test RMSE (Proj/Strict) = {ls_test_p:.2f}/{ls_test_s:.2f} m/s^2"
        )

    # Train SIVA GAN with fitted ICs across all seeds
    seed_results = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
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
            nn.Sigmoid(),
        )

        opt_G = optim.Adam(gen.parameters(), lr=8e-4, betas=(0.5, 0.999))
        opt_D = optim.Adam(disc.parameters(), lr=2e-4, betas=(0.5, 0.999))
        bce = nn.BCELoss()
        gamma = 10.0

        for _ in range(300):
            z = torch.randn(16, 8)
            fn, zeta = gen(z)

            opt_D.zero_grad()
            real_sample = y_tr.unsqueeze(0).unsqueeze(0).repeat(16, 1, 1)
            out_real = disc(real_sample)
            loss_real = bce(out_real, torch.full_like(out_real, 0.9))

            fake_waves = torch.stack(
                [synthesize_fitted(fn[i], zeta[i], y_tr, t_torch)[0] for i in range(16)]
            ).unsqueeze(1)
            out_fake = disc(fake_waves.detach())
            loss_fake = bce(out_fake, torch.full_like(out_fake, 0.1))
            loss_D = loss_real + loss_fake
            loss_D.backward()
            opt_D.step()

            opt_G.zero_grad()
            val_waves = torch.stack(
                [synthesize_fitted(fn[i], zeta[i], y_val, t_torch)[0] for i in range(16)]
            ).unsqueeze(1)
            out_val = disc(val_waves)
            loss_adv = bce(out_val, torch.full_like(out_val, 0.9))
            mse = torch.mean((fake_waves.squeeze(1) - y_tr.unsqueeze(0)) ** 2)
            loss_G = loss_adv + gamma * mse
            loss_G.backward()
            opt_G.step()

        with torch.no_grad():
            z_eval = torch.randn(2000, 8)
            fn_mc, zeta_mc = gen(z_eval)
            fn_mc_np = fn_mc.numpy()
            zeta_mc_np = zeta_mc.numpy()

        fn_m = float(np.mean(fn_mc_np))
        zeta_m = float(np.mean(zeta_mc_np))
        p2, s2 = eval_tap_rmse(fn_m, zeta_m, t_vec, tap2)
        p3, s3 = eval_tap_rmse(fn_m, zeta_m, t_vec, tap3)
        p4, s4 = eval_tap_rmse(fn_m, zeta_m, t_vec, tap4)
        test_p = 0.5 * (p3 + p4)
        test_s = 0.5 * (s3 + s4)

        if verbose:
            print(
                f"Seed {seed} SIVA with fitted ICs: "
                f"fn = {fn_m:.3f} +/- {np.std(fn_mc_np):.3f} Hz, "
                f"zeta = {zeta_m:.4f} +/- {np.std(zeta_mc_np):.4f} | "
                f"Test RMSE (Proj/Strict) = {test_p:.2f}/{test_s:.2f} m/s^2"
            )

        seed_results.append(
            {
                "seed": seed,
                "fn": fn_m,
                "zeta": zeta_m,
                "val_p": p2,
                "val_s": s2,
                "t3_p": p3,
                "t3_s": s3,
                "t4_p": p4,
                "t4_s": s4,
                "test_p": test_p,
                "test_s": test_s,
                "fn_mc": fn_mc_np,
                "zeta_mc": zeta_mc_np,
            }
        )

    fn_vals = [r["fn"] for r in seed_results]
    z_vals = [r["zeta"] for r in seed_results]
    tp_vals = [r["test_p"] for r in seed_results]
    ts_vals = [r["test_s"] for r in seed_results]

    summary = {
        "ls_fn": ls_fn,
        "ls_zeta": ls_zeta,
        "ls_test_p": ls_test_p,
        "ls_test_s": ls_test_s,
        "fn_mean": float(np.mean(fn_vals)),
        "fn_sd": float(np.std(fn_vals, ddof=1)),
        "zeta_mean": float(np.mean(z_vals)),
        "zeta_sd": float(np.std(z_vals, ddof=1)),
        "test_p_mean": float(np.mean(tp_vals)),
        "test_p_sd": float(np.std(tp_vals, ddof=1)),
        "test_s_mean": float(np.mean(ts_vals)),
        "test_s_sd": float(np.std(ts_vals, ddof=1)),
        "seed_results": seed_results,
    }

    if verbose:
        print("\n=== FITTED-IC 5-SEED SUMMARY ===")
        print(f"Identified fn:   {summary['fn_mean']:.2f} +/- {summary['fn_sd']:.2f} Hz")
        print(f"Identified zeta: {summary['zeta_mean']:.4f} +/- {summary['zeta_sd']:.4f}")
        print(
            f"Per-tap mean RMSE (Proj/Strict): "
            f"Tap 2 = {np.mean([r['val_p'] for r in seed_results]):.2f}/{np.mean([r['val_s'] for r in seed_results]):.2f} | "
            f"Tap 3 = {np.mean([r['t3_p'] for r in seed_results]):.2f}/{np.mean([r['t3_s'] for r in seed_results]):.2f} | "
            f"Tap 4 = {np.mean([r['t4_p'] for r in seed_results]):.2f}/{np.mean([r['t4_s'] for r in seed_results]):.2f}"
        )
        print(
            f"Mean Test RMSE:  {summary['test_p_mean']:.2f} +/- {summary['test_p_sd']:.2f} (Proj) | "
            f"{summary['test_s_mean']:.2f} +/- {summary['test_s_sd']:.2f} (Strict) m/s^2"
        )

    return summary


if __name__ == "__main__":
    run_fitted_ic_ablation()
