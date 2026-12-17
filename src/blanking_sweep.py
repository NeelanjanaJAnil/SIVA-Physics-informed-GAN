"""
Blanking-length sensitivity sweep for the cantilever free-decay study.

Evaluates classical damped-sinusoid least squares (free initial conditions) and
pure trajectory-MSE fixed-IC fits (gamma -> inf) across post-impact blanking
windows from 30 ms to 100 ms using the same 45 Hz zero-phase Butterworth
preprocessing and 70-sample decay window as run_siva_hybrid_pipeline.py.
"""

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.optimize import least_squares

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(BASE_DIR, "data", "exp_baseline_data.csv")
OUT_CSV = os.path.join(BASE_DIR, "files", "blanking_sweep_results.csv")


def load_filtered_baseline(csv_path):
    df = pd.read_csv(csv_path)
    t = df["time_seconds"].values
    a = df["acceleration_mps2"].values
    b, ac = butter(4, 45.0 / 50.0, btype="low")
    af = filtfilt(b, ac, a - a.mean())
    return t, af


def extract_taps(t, af, blank_s):
    ranges = [(1.2, 1.8), (2.7, 3.3), (4.5, 5.1), (6.4, 7.0)]
    out = []
    for t1, t2 in ranges:
        m = (t >= t1) & (t <= t2)
        tp = t[m][np.argmax(np.abs(af[m]))]
        d = (t >= tp + blank_s) & (t <= tp + blank_s + 0.70)
        td = t[d] - (tp + blank_s)
        ad = af[d] - af[d].mean()
        out.append((td[:70], ad[:70]))
    return out


def modal_basis(fn, z, tv):
    wn = 2.0 * np.pi * fn
    wd = wn * np.sqrt(max(1e-4, 1.0 - z * z))
    env = np.exp(-z * wn * tv)
    return np.column_stack([env * np.cos(wd * tv), env * np.sin(wd * tv)])


def ls_fit(tv, y):
    """Classical damped-sinusoid least squares (fn, zeta, C1, C2 free)."""
    def residual(p):
        P = modal_basis(p[0], p[1], tv)
        C = np.linalg.lstsq(P, y, rcond=None)[0]
        return P @ C - y

    best = None
    for f0 in (19.0, 20.0, 21.0, 22.0):
        sol = least_squares(residual, [f0, 0.02], bounds=([15.0, 0.001], [26.0, 0.2]))
        if best is None or sol.cost < best.cost:
            best = sol
    return best.x


def fixed_ic_fit(tv, y, fb, zb):
    """Pure trajectory MSE with 2-point finite-difference initial conditions."""
    dt = np.mean(np.diff(tv))
    a0 = y[0]
    ad0 = (y[1] - y[0]) / dt

    def residual(p):
        fn, z = p
        wn = 2.0 * np.pi * fn
        wd = wn * np.sqrt(max(1e-4, 1.0 - z * z))
        env = np.exp(-z * wn * tv)
        pred = env * (a0 * np.cos(wd * tv) + ((ad0 + z * wn * a0) / wd) * np.sin(wd * tv))
        return pred - y

    best = None
    for f0 in np.linspace(fb[0] + 0.3, fb[1] - 0.3, 6):
        for z0 in (0.01, 0.03):
            sol = least_squares(
                residual,
                [f0, min(z0, zb[1] - 1e-3)],
                bounds=([fb[0], zb[0]], [fb[1], zb[1]]),
            )
            if best is None or sol.cost < best.cost:
                best = sol
    return best.x


def main():
    t, af = load_filtered_baseline(DATA_FILE)
    rows = []
    for ms in (30, 40, 50, 60, 70, 100):
        T = extract_taps(t, af, ms / 1000.0)
        ls = np.array([ls_fit(*x) for x in T])
        fx_code = fixed_ic_fit(*T[0], (19.0, 22.0), (0.005, 0.050))
        fx_paper = fixed_ic_fit(*T[0], (18.0, 23.0), (0.005, 0.060))
        rows.append(
            dict(
                blank_ms=ms,
                LS_tap1_fn=ls[0, 0],
                LS_tap1_zeta=ls[0, 1],
                LS_4tap_fn=f"{ls[:, 0].mean():.2f} +/- {ls[:, 0].std(ddof=1):.2f}",
                LS_4tap_zeta=f"{ls[:, 1].mean():.4f} +/- {ls[:, 1].std(ddof=1):.4f}",
                fixedIC_code_fn=fx_code[0],
                fixedIC_code_zeta=fx_code[1],
                fixedIC_paper_fn=fx_paper[0],
                fixedIC_paper_zeta=fx_paper[1],
            )
        )

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    res_df = pd.DataFrame(rows).round(4)
    print(res_df.to_string(index=False))

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    res_df.to_csv(OUT_CSV, index=False)
    print(f"\n[SAVED] {OUT_CSV}")

    t50 = extract_taps(t, af, 0.05)
    rms_vals = [round(float(np.sqrt(np.mean(y**2))), 2) for _, y in t50]
    print("Signal RMS for Taps 1-4 at 50 ms (zero-predictor RMSE):", rms_vals)


if __name__ == "__main__":
    main()
