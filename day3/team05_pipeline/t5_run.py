"""Team 05 Day 3 runner.

  python t5_run.py synth-denoise   # A: denoisers on known-truth data, SNR 20 and 10, no motion
  python t5_run.py synth-motion    # B: known motion + dropouts at SNR 20: motion correction on/off x denoiser
  python t5_run.py real [--denoise mppca] [--motion]   # C: Hannover: maps + fit quality, saved as NIfTI
Results tables go to ~/data/zebra-placenta/team05_output/*.csv (summary numbers only).
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import t5_core as c
import t5_denoise as d
import t5_motion as m
import t5_synth as syn

DENOISERS = ["none", "mppca", "p2s_ols", "p2s_mlp_linear", "p2s_mlp_relu", "p2s_mlp_tanh", "p2s_mlp_sigmoid"]


def real_1c(data, grad, mask):
    da, g = c.prepare(data, grad)
    return c.fit_1c(da[mask], g)


def run_synth_denoise(data, grad, mask, snrs=(20, 10), methods=DENOISERS):
    P1 = real_1c(data, grad, mask)
    rows = []
    for snr in snrs:
        noisy, clean, X, info = syn.make(data, grad, mask, P1, snr=snr)
        for name in methods:
            t = time.time()
            proc = d.METHODS[name](noisy, grad[:, 3], mask)
            td = time.time() - t
            r = syn.score(proc, clean, grad, mask, X, sigma_norm=1 / snr)
            rows.append({"snr": snr, "denoiser": name, "denoise_s": round(td, 1), **r})
            print(pd.DataFrame([rows[-1]]).round(3).to_string(index=False, header=len(rows) == 1), flush=True)
    return pd.DataFrame(rows)


def run_synth_motion(data, grad, mask, snr=20, methods=("none", "mppca")):
    P1 = real_1c(data, grad, mask)
    noisy, clean, X, info = syn.make(data, grad, mask, P1, snr=snr, motion=True)
    print(f"truth: moved {info['moved']}  dropped {info['dropped']}", flush=True)
    rows = []
    for name in methods:
        den = d.METHODS[name](noisy, grad[:, 3], mask)
        for mc in (False, True):
            keep = None
            proc = den
            extra = {}
            if mc:
                proc, keep, log = m.correct(den, grad, mask)
                rej = set(np.where(~keep)[0].tolist())
                bad = set(info["moved"]) | set(info["dropped"])
                extra = {"rejected": len(rej), "rejected_true_dropouts": len(rej & set(info["dropped"])),
                         "rejected_clean_vols": len(rej - bad)}
            r = syn.score(proc, clean, grad, mask, X, keep=keep, sigma_norm=1 / snr)
            rows.append({"snr": snr, "denoiser": name, "motion_corr": mc, **extra, **r})
            print(pd.DataFrame([rows[-1]]).round(3).to_string(index=False), flush=True)
    return pd.DataFrame(rows)


def run_real(data, grad, mask, aff, denoiser="none", motion=False, n2c=None):
    tag = f"{denoiser}{'_mc' if motion else ''}"
    proc, keep = d.METHODS[denoiser](data, grad[:, 3], mask), np.ones(grad.shape[0], bool)
    if motion:
        proc, keep, log = m.correct(proc, grad, mask)
    da, g = c.prepare(proc[..., keep], grad[keep])
    Y = da[mask]
    P = c.fit_1c(Y, g)
    idx = np.arange(len(Y)) if n2c is None else np.random.default_rng(0).choice(len(Y), n2c, replace=False)
    P2 = c.fit_2c_many(Y[idx], g, P[idx])
    # per-voxel RSS / BIC: 1c (k=2) vs 2c (k=5)
    s1 = c.t2adc_signal(P[idx, :1], P[idx, 1:], g[:, 3], g[:, 4])
    s2 = np.stack([c.t2ivim_signal(x, g) for x in P2])
    n = Y.shape[1]
    rss1, rss2 = ((Y[idx] - s1) ** 2).sum(1), ((Y[idx] - s2) ** 2).sum(1)
    bic1, bic2 = n * np.log(rss1 / n) + 2 * np.log(n), n * np.log(rss2 / n) + 5 * np.log(n)
    c.save(c.to_img(P, mask), aff, f"hannover_1c_{tag}.nii.gz")
    if n2c is None:
        c.save(c.to_img(P2, mask), aff, f"hannover_2c_{tag}.nii.gz")
    summ = {"run": tag, "vols_kept": int(keep.sum()),
            "T2*_med": float(np.nanmedian(P[:, 0])), "ADC_med": float(np.nanmedian(P[:, 1])),
            "f_med": float(np.nanmedian(P2[:, 0])), "f_IQR": float(np.subtract(*np.nanpercentile(P2[:, 0], [75, 25]))),
            "Dt_med": float(np.nanmedian(P2[:, 4])), "RSS1_med": float(np.median(rss1)),
            "RSS2_med": float(np.median(rss2)), "2c_preferred_%": float(100 * np.mean(bic2 < bic1))}
    print(pd.DataFrame([summ]).round(5).to_string(index=False), flush=True)
    return pd.DataFrame([summ])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["synth-denoise", "synth-motion", "real"])
    ap.add_argument("--denoise", default="none")
    ap.add_argument("--motion", action="store_true")
    ap.add_argument("--methods", default=None, help="comma list of denoisers")
    ap.add_argument("--n2c", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(c.OUT, exist_ok=True)
    data, grad, mask, aff, s = c.load()
    t0 = time.time()
    if a.mode == "synth-denoise":
        df = run_synth_denoise(data, grad, mask, methods=a.methods.split(",") if a.methods else DENOISERS)
    elif a.mode == "synth-motion":
        df = run_synth_motion(data, grad, mask, methods=a.methods.split(",") if a.methods else ("none", "mppca"))
    else:
        df = run_real(data, grad, mask, aff, a.denoise, a.motion, a.n2c)
    name = f"{a.mode}{'_' + a.denoise if a.mode == 'real' else ''}{'_mc' if a.motion else ''}.csv"
    df.to_csv(os.path.join(c.OUT, name), index=False)
    print(f"saved {name}  ({time.time() - t0:.0f}s)")
