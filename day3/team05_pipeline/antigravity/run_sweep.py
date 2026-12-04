"""Runner for Method B (Antigravity / Carbon) Day 3 experiments.

Modes:
  python antigravity/run_sweep.py check       # Verify J-invariance and paths
  python antigravity/run_sweep.py part1       # Today: SNR 20, h=32, d=1, 7 activations, seed 0 (4 cores)
  python antigravity/run_sweep.py overnight   # Tonight: full grid (seeds 0,1 -> seed 2) + output-layer test (12 cores)
  python antigravity/run_sweep.py report      # Generate antigravity/RESULTS_B.md from scores.csv + timings.csv
"""
import argparse
import datetime as dt
import glob
import os
import subprocess
import sys
import time
import traceback

import nibabel as nib
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, PIPELINE_DIR)
sys.path.insert(0, HERE)

import t5_core as c  # noqa: E402
from p2s_torch import ACTIVATIONS, denoise_p2s_mlp, verify_j_invariance  # noqa: E402

SHARED_DIR = os.path.join(c.OUT, "shared")
OUT_DIR = os.path.join(c.OUT, "antigravity")
SCORES_CSV = os.path.join(SHARED_DIR, "scores.csv")
TIMINGS_CSV = os.path.join(OUT_DIR, "timings.csv")
PROGRESS_LOG = os.path.join(HERE, "progress.log")
RESULTS_MD = os.path.join(HERE, "RESULTS_B.md")


def log_progress(msg):
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(PROGRESS_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def cleanup_out_dir():
    os.makedirs(OUT_DIR, exist_ok=True)
    for p in glob.glob(os.path.join(OUT_DIR, "*.nii.gz")):
        try:
            os.remove(p)
        except OSError:
            pass


def existing_runs():
    if not os.path.exists(SCORES_CSV):
        return set()
    df = pd.read_csv(SCORES_CSV)
    return set(zip(df["label"].astype(str), df["set"].astype(str)))


def record_timing(row):
    os.makedirs(OUT_DIR, exist_ok=True)
    write_header = not os.path.exists(TIMINGS_CSV)
    pd.DataFrame([row]).to_csv(TIMINGS_CSV, mode="a", header=write_header, index=False)


def run_single(noisy_cache, mask, aff, set_name, act, hidden, depth, seed, out_act="linear", n_jobs=4, label=None):
    if label is None:
        suffix = "" if out_act == "linear" else f"_out{out_act[:3]}"
        label = f"B_{act}_h{hidden}_d{depth}{suffix}_s{seed}"

    done = existing_runs()
    if (label, set_name) in done:
        log_progress(f"SKIP {label} on {set_name} (already in scores.csv)")
        return

    cleanup_out_dir()
    out_path = os.path.join(OUT_DIR, f"{label}_{set_name}.nii.gz")
    t_start = time.time()
    try:
        noisy = noisy_cache[set_name]
        denoised, stats = denoise_p2s_mlp(
            noisy, mask, activation=act, hidden=hidden, depth=depth,
            seed=seed, out_act=out_act, n_jobs=n_jobs
        )
        t_den = stats["denoise_s"]

        nib.save(nib.Nifti1Image(denoised, aff), out_path)

        t_sc0 = time.time()
        env = os.environ.copy()
        env["LOKY_MAX_CPU_COUNT"] = str(n_jobs)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        subprocess.run(
            [sys.executable, "t5_shared.py", "score", out_path, "--set", set_name, "--label", label],
            cwd=PIPELINE_DIR, env=env, check=True
        )
        t_score = round(time.time() - t_sc0, 2)
    finally:
        if os.path.exists(out_path):
            os.remove(out_path)

    total_s = round(time.time() - t_start, 2)
    record_timing({
        "label": label, "set": set_name, "activation": act, "hidden": hidden,
        "depth": depth, "seed": seed, "out_act": out_act, "n_jobs": n_jobs,
        "denoise_s": t_den, "score_s": t_score, "total_s": total_s,
        "mean_epochs": stats["mean_epochs"],
    })

    df_sc = pd.read_csv(SCORES_CSV)
    sub = df_sc[(df_sc["label"] == label) & (df_sc["set"] == set_name)]
    if len(sub) > 0:
        r = sub.iloc[-1]
        log_progress(
            f"DONE {label} [{set_name}] | den={t_den:.1f}s sc={t_score:.1f}s tot={total_s:.1f}s ep={stats['mean_epochs']} | "
            f"nrmse={r['nrmse_img']:.4f} lowb={r['nrmse_lowb']:.4f} "
            f"f_err={r['f_medAbsErr%']:.2f}% f_bias={r['f_bias%']:+.2f}% ADC_err={r['ADC_medAbsErr%']:.2f}%"
        )
    else:
        log_progress(f"DONE {label} [{set_name}] | tot={total_s:.1f}s (row not found in scores.csv)")


def load_inputs(sets_needed):
    _, _, mask, aff, _ = c.load()
    noisy_cache = {}
    for s_name in sets_needed:
        p = os.path.join(SHARED_DIR, f"{s_name}.nii.gz")
        noisy_cache[s_name] = nib.load(p).get_fdata().astype(np.float32)
    return noisy_cache, mask, aff


def run_part1():
    torch.set_num_threads(4)
    os.makedirs(OUT_DIR, exist_ok=True)
    log_progress("=== Starting Part 1: SNR 20, hidden=32, depth=1, 7 activations, seed=0 (4 cores) ===")
    noisy_cache, mask, aff = load_inputs(["snr20"])

    for act in ACTIVATIONS:
        try:
            run_single(noisy_cache, mask, aff, "snr20", act, hidden=32, depth=1, seed=0, out_act="linear", n_jobs=4)
        except Exception as e:
            log_progress(f"ERROR in Part 1 ({act}): {e}\n{traceback.format_exc()}")
            cleanup_out_dir()

    print_part1_table()


def print_part1_table():
    if not os.path.exists(SCORES_CSV):
        return
    df = pd.read_csv(SCORES_CSV)
    tdf = pd.read_csv(TIMINGS_CSV) if os.path.exists(TIMINGS_CSV) else pd.DataFrame()
    rows = []
    for act in ACTIVATIONS:
        lbl = f"B_{act}_h32_d1_s0"
        s_sub = df[(df["label"] == lbl) & (df["set"] == "snr20")]
        if len(s_sub) == 0:
            continue
        r = s_sub.iloc[-1]
        den_s = np.nan
        if len(tdf) > 0:
            t_sub = tdf[(tdf["label"] == lbl) & (tdf["set"] == "snr20")]
            if len(t_sub) > 0:
                den_s = float(t_sub.iloc[-1]["denoise_s"])
        rows.append({
            "activation": act,
            "nrmse_img": round(float(r["nrmse_img"]), 4),
            "nrmse_lowb": round(float(r["nrmse_lowb"]), 4),
            "f_medAbsErr%": round(float(r["f_medAbsErr%"]), 2),
            "f_bias%": round(float(r["f_bias%"]), 2),
            "ADC_medAbsErr%": round(float(r["ADC_medAbsErr%"]), 2),
            "denoise_s": round(den_s, 1) if np.isfinite(den_s) else None,
        })
    out_df = pd.DataFrame(rows)
    print("\n=== PART 1 SUMMARY TABLE (SNR 20, hidden=32, depth=1, seed=0) ===", flush=True)
    print(out_df.to_string(index=False), flush=True)


def pick_best_from_grid():
    df = pd.read_csv(SCORES_CSV)
    sub = df[(df["set"] == "snr20") & (df["label"].str.startswith("B_")) & (~df["label"].str.contains("_out"))].copy()
    records = []
    for act in ACTIVATIONS:
        for h in [16, 64]:
            for d_val in [1, 2]:
                lbls = [f"B_{act}_h{h}_d{d_val}_s{s}" for s in [0, 1, 2]]
                m = sub[sub["label"].isin(lbls)]
                if len(m) > 0:
                    records.append((float(m["f_medAbsErr%"].mean()), act, h, d_val))
    if not records:
        return "relu", 64, 1
    records.sort(key=lambda x: x[0])
    _, best_act, best_h, best_d = records[0]
    return best_act, best_h, best_d


def run_overnight():
    torch.set_num_threads(12)
    os.makedirs(OUT_DIR, exist_ok=True)
    log_progress("=== Starting Part 2 (Overnight): Full Grid (seeds 0,1 -> seed 2) + Output-Layer Test (12 cores) ===")
    noisy_cache, mask, aff = load_inputs(["snr20", "snr10"])

    # Phase 1: Seeds 0 and 1 across full grid; Phase 2: Seed 2 across full grid
    for seed in [0, 1, 2]:
        log_progress(f"--- Overnight Grid Pass: seed={seed} ---")
        for set_name in ["snr20", "snr10"]:
            for depth in [1, 2]:
                for hidden in [16, 64]:
                    for act in ACTIVATIONS:
                        try:
                            run_single(
                                noisy_cache, mask, aff, set_name, act,
                                hidden=hidden, depth=depth, seed=seed, out_act="linear", n_jobs=12
                            )
                        except Exception as e:
                            log_progress(f"ERROR ({act}, h={hidden}, d={depth}, s={seed}, {set_name}): {e}\n{traceback.format_exc()}")
                            cleanup_out_dir()

    # Phase 3: Output-layer test (best hidden activation: linear vs sigmoid output [0, 1], SNR 20, 3 seeds)
    best_act, best_h, best_d = pick_best_from_grid()
    log_progress(f"--- Output-Layer Test on SNR 20: best=({best_act}, h={best_h}, d={best_d}), 3 seeds ---")
    for seed in [0, 1, 2]:
        try:
            run_single(
                noisy_cache, mask, aff, "snr20", best_act,
                hidden=best_h, depth=best_d, seed=seed, out_act="sigmoid", n_jobs=12
            )
        except Exception as e:
            log_progress(f"ERROR in output-layer sigmoid test (s={seed}): {e}\n{traceback.format_exc()}")
            cleanup_out_dir()

    write_report()
    log_progress("=== Overnight Sweep & RESULTS_B.md Complete ===")


def write_report():
    if not os.path.exists(SCORES_CSV):
        log_progress("Cannot write report: scores.csv missing")
        return
    df = pd.read_csv(SCORES_CSV).drop_duplicates(subset=["label", "set"], keep="last")
    tdf = pd.read_csv(TIMINGS_CSV).drop_duplicates(subset=["label", "set"], keep="last") if os.path.exists(TIMINGS_CSV) else pd.DataFrame()

    lines = [
        "# Method B Results: Self-Supervised PyTorch Patch2Self-MLP & Activation Sweep",
        "",
        "## 1. Setup",
        "- **Model:** J-invariant PyTorch Patch2Self-MLP (102 volume-specific MLPs with zeroed target-volume input weights, trained inside the mask bounding box + 4 voxels with per-volume standardisation and 10% held-out voxel early stopping).",
        "- **Grid:** 7 hidden activations (`identity`, `relu`, `leakyrelu`, `elu`, `gelu`, `tanh`, `sigmoid`) × hidden sizes `{16, 64}` × depths `{1, 2}` × 3 seeds (`0, 1, 2`) at `SNR 20` and `SNR 10` (plus Part 1 `hidden=32, depth=1, seed=0` at `SNR 20`).",
        "",
    ]

    # Baselines from scores.csv
    base_labels = [("baseline_none", "Raw noisy (`none`)"), ("A_none", "MP-PCA"), ("C_p2s_ols", "DIPY Patch2Self (OLS)"), ("C_p2s_mlp_relu", "Sklearn P2S-MLP (ReLU, h=32)")]
    lines.append("## 2. Reference Baselines (`scores.csv`)")
    lines.append("")
    lines.append("| Method | Set | `nrmse_img` | `nrmse_lowb` | `f_medAbsErr%` | `f_bias%` | `ADC_medAbsErr%` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for s_name in ["snr20", "snr10"]:
        for lbl, pretty in base_labels:
            m = df[(df["label"] == lbl) & (df["set"] == s_name)]
            if len(m) > 0:
                r = m.iloc[-1]
                lines.append(f"| {pretty} | `{s_name}` | {r['nrmse_img']:.4f} | {r['nrmse_lowb']:.4f} | {r['f_medAbsErr%']:.2f}% | {r['f_bias%']:+.2f}% | {r['ADC_medAbsErr%']:.2f}% |")
    lines.append("")

    # Main sweep per SNR (aggregated across seeds for best architecture & pooled across {16,64}x{1,2})
    for s_name in ["snr20", "snr10"]:
        lines.append(f"## 3. Activation Sweep — `{s_name.upper()}` (Mean ± SD across seeds)")
        lines.append("")
        lines.append("| Activation | Config (`h`, `d`) | `nrmse_img` | `nrmse_lowb` | `f_medAbsErr%` | `f_bias%` | `ADC_medAbsErr%` | Denoise (s) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for h in [16, 64]:
            for d_val in [1, 2]:
                for act in ACTIVATIONS:
                    lbls = [f"B_{act}_h{h}_d{d_val}_s{s}" for s in [0, 1, 2]]
                    m = df[(df["set"] == s_name) & (df["label"].isin(lbls))]
                    if len(m) == 0:
                        continue
                    tm = tdf[(tdf["set"] == s_name) & (tdf["label"].isin(lbls))] if len(tdf) > 0 else pd.DataFrame()
                    den_str = f"{tm['denoise_s'].mean():.1f}" if len(tm) > 0 else "—"
                    lines.append(
                        f"| `{act}` | `h={h}, d={d_val}` (n={len(m)}) | "
                        f"{m['nrmse_img'].mean():.4f} ± {m['nrmse_img'].std(ddof=1) if len(m)>1 else 0:.4f} | "
                        f"{m['nrmse_lowb'].mean():.4f} ± {m['nrmse_lowb'].std(ddof=1) if len(m)>1 else 0:.4f} | "
                        f"{m['f_medAbsErr%'].mean():.2f} ± {m['f_medAbsErr%'].std(ddof=1) if len(m)>1 else 0:.2f}% | "
                        f"{m['f_bias%'].mean():+.2f}% | "
                        f"{m['ADC_medAbsErr%'].mean():.2f} ± {m['ADC_medAbsErr%'].std(ddof=1) if len(m)>1 else 0:.2f}% | "
                        f"{den_str} |"
                    )
        lines.append("")

    # Output-layer test
    sig_rows = df[(df["set"] == "snr20") & (df["label"].str.contains("_outsig_"))]
    if len(sig_rows) > 0:
        sample_lbl = sig_rows.iloc[0]["label"]
        prefix = sample_lbl.split("_outsig_")[0]
        lin_lbls = [f"{prefix}_s{s}" for s in [0, 1, 2]]
        sig_lbls = [f"{prefix}_outsig_s{s}" for s in [0, 1, 2]]
        mlin = df[(df["set"] == "snr20") & (df["label"].isin(lin_lbls))]
        msig = df[(df["set"] == "snr20") & (df["label"].isin(sig_lbls))]
        lines.append(f"## 4. Output-Layer Test (`{prefix}` on `snr20`, 3 seeds)")
        lines.append("")
        lines.append("| Output Layer | Target Scaling | `nrmse_img` | `nrmse_lowb` | `f_medAbsErr%` | `f_bias%` | `ADC_medAbsErr%` |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for name, tscale, m in [("Linear", "z-score (`mu, sd`)", mlin), ("Sigmoid", "min-max `[0, 1]`", msig)]:
            if len(m) > 0:
                lines.append(
                    f"| {name} | {tscale} | "
                    f"{m['nrmse_img'].mean():.4f} ± {m['nrmse_img'].std(ddof=1) if len(m)>1 else 0:.4f} | "
                    f"{m['nrmse_lowb'].mean():.4f} ± {m['nrmse_lowb'].std(ddof=1) if len(m)>1 else 0:.4f} | "
                    f"{m['f_medAbsErr%'].mean():.2f} ± {m['f_medAbsErr%'].std(ddof=1) if len(m)>1 else 0:.2f}% | "
                    f"{m['f_bias%'].mean():+.2f}% | "
                    f"{m['ADC_medAbsErr%'].mean():.2f} ± {m['ADC_medAbsErr%'].std(ddof=1) if len(m)>1 else 0:.2f}% |"
                )
        lines.append("")

    with open(RESULTS_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log_progress(f"Wrote preliminary report to {RESULTS_MD}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "part1", "overnight", "report"])
    args = ap.parse_args()
    if args.mode == "check":
        for act in ACTIVATIONS:
            verify_j_invariance(activation=act, out_act="linear")
        verify_j_invariance(activation="relu", out_act="sigmoid")
        print("All J-invariance checks passed (exact 0.0 sensitivity to target volume j).", flush=True)
        print("SCORES_CSV exists:", os.path.exists(SCORES_CSV), flush=True)
    elif args.mode == "part1":
        run_part1()
    elif args.mode == "overnight":
        run_overnight()
    elif args.mode == "report":
        write_report()
