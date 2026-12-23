#!/usr/bin/env python3
"""
Step 5 - Uncertainty of the powder-averaged T1 and T2 from block averaging.

The trajectory is divided into consecutive blocks (5 blocks of 2 ns for the
10 ns trajectories). T1 and T2 of every block are computed as in
step2f_powder_averaged_relaxation.py (TCFs of h_0 and h_+-1 averaged over the
Xe atoms and fitted separately, sin(theta)-weighted powder average), with a
fit window of 500 ps, at which T1 and T2 are converged. The time averages of
h_0 and h_1 are subtracted from the full trajectory before the division.

    SEM(T) = T * SEM(R) / <R>,  R = 1/T,  SEM(R) = s_R / sqrt(n_blocks)

with T from the full trajectory (output of step2f). This replaces the SEM over
the Xe atoms (step 4), which is too small when the atoms are few or when their
dynamics are correlated, as in the (10,0) SWCNT.

Usage
-----
    python step5_block_averaging.py \\
        --assembled results/<run_id>/<run_id>_assembled.npz \\
        --powder results/<run_id>/<run_id>_powder_relaxation.npz \\
        --update-per-track results/<run_id>/<run_id>_powder_relaxation_per_track.npz \\
        --out results/<run_id>/<run_id>_block_uncertainty.npz

--update-per-track is optional. It writes the new SEM to the step 4 output, from
which the plotting scripts read the error bars (the SEM over the atoms is kept
as T1_sem_atoms and T2_sem_atoms).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "powder_averaged_relaxation"))
from step2f_powder_averaged_relaxation import (GAMMA_XE_DEFAULT, bi_exp, fft_corr, lab_frame_h0_h1,
                                               lorentzian_sum, mono_exp, powder_average_rate)


def fit_block(t_ps, y):
    """Bi-exponential fit (mono-exponential if it fails), amplitudes >= 0. The
    correlation times are limited to the fit window, because a longer one is not
    resolved in a short block and would give a wrong J(0)."""
    s, tmax = max(np.abs(y).max(), 1e-30), t_ps[-1]
    try:
        p, _ = curve_fit(bi_exp, t_ps, y / s, p0=[0.8, 1.0, 0.2, min(50.0, tmax / 2)], maxfev=50000,
                         bounds=([0, 1e-3, 0, 1e-3], [5, tmax, 5, tmax]))
        return [p[0] * s, p[2] * s], [p[1], p[3]]
    except RuntimeError:
        p, _ = curve_fit(mono_exp, t_ps, y / s, p0=[1.0, 2.0], maxfev=20000, bounds=([0, 1e-3], [5, tmax]))
        return [p[0] * s], [p[1]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assembled", required=True, type=Path)
    ap.add_argument("--powder", required=True, type=Path, help="output of step2f")
    ap.add_argument("--update-per-track", type=Path, default=None, help="output of step 4 to update")
    ap.add_argument("--gamma-xe", type=float, default=GAMMA_XE_DEFAULT)
    ap.add_argument("--n-angles", type=int, default=10)
    ap.add_argument("--n-blocks", type=int, default=5)
    ap.add_argument("--fit-max-lag-ps", type=float, default=500.0)
    ap.add_argument("--b0-fields", type=float, nargs="+", default=[9.4, 14.1])
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    d = np.load(args.assembled)
    tensor, dt_fs = d["tensor"], float(d["dt_fs"])
    powder = np.load(args.powder, allow_pickle=True)["powder"].item()
    nq, n_atoms, n_blocks = tensor.shape[0] // args.n_blocks, tensor.shape[1], args.n_blocks
    lag_ps = np.arange(nq) * dt_fs / 1000.0
    mask = lag_ps <= args.fit_max_lag_ps
    t = lag_ps[mask]
    theta = list(np.linspace(0.0, 90.0, args.n_angles))
    T = {B0: np.empty((n_blocks, args.n_angles, 2)) for B0 in args.b0_fields}
    for i, th in enumerate(theta):
        h0, h1 = lab_frame_h0_h1(tensor, args.gamma_xe, math.radians(th))
        h0, h1 = h0 - h0.mean(axis=0), h1 - h1.mean(axis=0)
        for q in range(n_blocks):
            s = slice(q * nq, (q + 1) * nq)
            c0 = np.mean([fft_corr(h0[s, k]).real[mask] for k in range(n_atoms)], axis=0)
            c1 = np.mean([fft_corr(h1[s, k]).real[mask] for k in range(n_atoms)], axis=0)
            f0, f1 = fit_block(t, c0), fit_block(t, c1)
            J0 = lorentzian_sum(0.0, f0[0], [x * 1e-12 for x in f0[1]])[0]
            for B0 in args.b0_fields:
                J1 = lorentzian_sum(abs(args.gamma_xe) * B0, f1[0], [x * 1e-12 for x in f1[1]])[0]
                T[B0][q, i] = 1.0 / (6.0 * B0**2 * J1), 1.0 / (B0**2 * (4.0 * J0 + 3.0 * J1))

    blocks, sem = {}, {}
    for B0 in args.b0_fields:
        blocks[B0] = {n: np.array([powder_average_rate(theta, T[B0][q, :, j]) for q in range(n_blocks)])
                      for j, n in enumerate(("T1", "T2"))}
        sem[B0] = {}
        for n, x in blocks[B0].items():
            R = 1.0 / x
            sem[B0][n] = float(powder[B0][n] * R.std(ddof=1) / np.sqrt(n_blocks) / R.mean())
            print(f"B0={B0:g}T  {n} = {powder[B0][n]:.4e} +- {sem[B0][n]:.2e} s  "
                  f"(blocks: {', '.join(f'{v:.0f}' for v in x)})")
    np.savez_compressed(args.out, blocks=blocks, sem=sem, n_blocks=n_blocks, fit_max_lag_ps=args.fit_max_lag_ps)
    print(f"Wrote {args.out}")

    if args.update_per_track:
        with np.load(args.update_per_track, allow_pickle=True) as f:
            keep = {k: f[k] for k in f.files}
        summary = keep["summary"].item()
        for B0 in args.b0_fields:
            for n in ("T1", "T2"):
                summary[B0].setdefault(f"{n}_sem_atoms", summary[B0][f"{n}_sem"])
                summary[B0][f"{n}_sem"] = sem[B0][n]
        keep["summary"] = summary
        np.savez_compressed(args.update_per_track, **keep)
        print(f"Updated the SEM in {args.update_per_track}")


if __name__ == "__main__":
    main()
