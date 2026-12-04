"""MRI TogetherThon 2026 · Team 18 · one figure per pipeline step, for README.md, from the stages' output folders.

Run in the TogetherThon container, after run_pipeline.sh, from the repository's root:  python3 docs/make_figures.py
Writes docs/1_sequence.png ... docs/5_analysis.png. Any number of volumes (b-values).
"""
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pypulseq as pp  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
GAMMA = 42.577e6                                         # Hz/T
TR = 8.0                                                 # s, one volume
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})


def show(ax, img, title, **kw):
    ax.imshow(img.T, origin="lower", cmap=kw.pop("cmap", "gray"), **kw)
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])


def grid(n, height):
    """A figure with n panels, at most four per row."""
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(11, height * rows), constrained_layout=True, squeeze=False)
    for a in ax.flat[n:]:
        a.axis("off")
    return fig, ax.flat


# 1 sequence: the x gradient of every diffusion-weighted volume around its diffusion encoding, and the k-space of a readout
seq = pp.Sequence(); seq.read(str(ROOT / "day1/sequence/output/sequence.seq"))
bvals = np.atleast_1d(np.loadtxt(ROOT / "day1/sequence/output/bvals"))
waves = seq.waveforms_and_times(append_RF=True)[0]
k_adc = seq.calculate_kspace()[0]
n_vol = len(bvals)
per = k_adc.shape[1] // n_vol
top = int(np.argmax(bvals))                               # the highest b-value's volume
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[2.2, 1]), constrained_layout=True)
for w, name, colour in zip(waves[1:3], ("Gy", "Gz"), ("#f47230", "#00b894")):
    sel = (w[0] >= top * TR) & (w[0] <= top * TR + 0.09)
    ax[0].plot((w[0][sel] - top * TR) * 1e3, w[1][sel] / GAMMA * 1e3, color=colour, lw=1, alpha=0.6, label=name)
for v in np.argsort(bvals)[::-1]:
    if bvals[v] > 0:
        sel = (waves[0][0] >= v * TR) & (waves[0][0] <= v * TR + 0.09)
        ax[0].plot((waves[0][0][sel] - v * TR) * 1e3, waves[0][1][sel] / GAMMA * 1e3, lw=1.2,
                   color=plt.cm.Blues(0.35 + 0.65 * bvals[v] / bvals.max()), label=f"Gx, b = {bvals[v]:g}")
ax[0].set_xlabel("time in each volume (ms)"); ax[0].set_ylabel("gradient (mT/m)")
ax[0].legend(frameon=False, ncol=3, fontsize=8)
ax[0].set_title("Spin-echo EPI, TE 47 ms: diffusion gradients (x) scaled by √b around the 180°, then the EPI readout")
kx, ky = k_adc[0, per * top:per * (top + 1)], k_adc[1, per * top:per * (top + 1)]
ax[1].plot(kx, ky, ".", ms=1, color="#257de0")
ax[1].set_xlabel("kx (1/m)"); ax[1].set_ylabel("ky (1/m)"); ax[1].set_title("k-space of one volume: 48 of 64 lines")
fig.suptitle(f"1 · Sequence: sequence.seq, {n_vol} volumes (b = " + ", ".join(f"{b:g}" for b in bvals) + " s/mm²), labels REP and LIN",
             x=0.01, ha="left", fontsize=12)
fig.savefig(DOCS / "1_sequence.png", dpi=90); plt.close(fig)

# 2 simulation: the raw k-space of each volume in raw.mrd, as the counters place it
with h5py.File(ROOT / "day2/simulation/output/raw.mrd", "r") as f:
    acq = f["dataset/data"][:]
heads = acq["head"]
reps = np.array([h["idx"]["repetition"] for h in heads]); lines = np.array([h["idx"]["kspace_encode_step_1"] for h in heads])
data = [np.asarray(d, np.float32).view(np.complex64) for d in acq["data"]]
n_s = max(len(d) for d in data)
fig, ax = grid(n_vol, 3.0)
for v in range(n_vol):
    k = np.zeros((64, n_s), complex)
    for r, l, d in zip(reps, lines, data):
        if r == v:
            k[l, :len(d)] = d
    ax[v].imshow(np.log1p(np.abs(k)), cmap="magma", aspect="auto", origin="lower")
    ax[v].set_title(f"volume {v} (b = {bvals[v]:g}): {np.sum(reps == v)} lines", fontsize=9)
    ax[v].set_xlabel("readout sample", fontsize=8); ax[v].set_ylabel("line", fontsize=8)
fig.suptitle("2 · Simulation: KomaMRI on the placenta phantom (flow + breathing + fetal kicks), raw.mrd, log |k|",
             x=0.01, ha="left", fontsize=12)
fig.savefig(DOCS / "2_simulation.png", dpi=90); plt.close(fig)

# 3 reconstruction and 4 post-processing
rec = nib.load(ROOT / "day2/reconstruction/output/dwi.nii.gz").get_fdata()[:, :, 0, :]
post = nib.load(ROOT / "day3/postprocessing/output/dwi.nii.gz").get_fdata()[:, :, 0, :]
level = np.percentile(rec[..., 0], 99.5)
fig, ax = grid(n_vol, 1.9)
for v in range(n_vol):
    show(ax[v], rec[..., v], f"dwi.nii.gz, b = {bvals[v]:g}", vmin=0, vmax=level)
fig.suptitle("3 · Reconstruction: readout delay and even–odd phase fitted by entropy, ramp regridding, zero-filled partial Fourier",
             x=0.01, ha="left", fontsize=12)
fig.savefig(DOCS / "3_reconstruction.png", dpi=90); plt.close(fig)


def overlay(a, b):
    return np.clip(np.stack([a / level, b / level, a / level], axis=-1), 0, 1)


fig, ax = plt.subplots(1, 2, figsize=(11, 3.2), constrained_layout=True)
for a, img, title in ((ax[0], rec, f"before: b = 0 (magenta) and b = {bvals[top]:g} (green)"),
                      (ax[1], post, f"after: b = {bvals[top]:g} moved onto b = 0")):
    a.imshow(np.transpose(overlay(img[..., 0], img[..., top]), (1, 0, 2)), origin="lower")
    a.set_title(title); a.set_xticks([]); a.set_yticks([])
fig.suptitle("4 · Post-processing: rigid (phase cross-correlation) + non-rigid (TV-L1 on the outlines) registration",
             x=0.01, ha="left", fontsize=12)
fig.savefig(DOCS / "4_postprocessing.png", dpi=90); plt.close(fig)

# 5 analysis: the ADC map, the IVIM perfusion fraction when the stage wrote one, and metrics.json
ana = ROOT / "day4/analysis/output"
maps = [("adc.nii.gz", "ADC (mm²/s)", dict(cmap="viridis", vmin=0, vmax=0.004))]
if (ana / "f.nii.gz").is_file():
    maps.append(("f.nii.gz", "IVIM f", dict(cmap="magma", vmin=0, vmax=1)))
metrics = json.loads((ana / "metrics.json").read_text())
fig, ax = plt.subplots(1, len(maps) + 1, figsize=(5.2 * len(maps) + 4.6, 3.6),
                       gridspec_kw=dict(width_ratios=[1.6] * len(maps) + [1.3]), constrained_layout=True)
for a, (name, label, kw) in zip(ax, maps):
    im = a.imshow(nib.load(ana / name).get_fdata()[:, :, 0].T, origin="lower", **kw)
    fig.colorbar(im, ax=a, label=label); a.set_xticks([]); a.set_yticks([]); a.set_title(name)
keys = ["b_values", "object_voxels", "noise_sigma", "snr_b0", f"snr_b{bvals.max():g}", "ghost_to_signal_b0",
        "denoising", "adc_definition", "adc_median_mm2_s", "adc_iqr_mm2_s", "ivim_f_median", "ivim_dstar_median",
        "ivim_d_median", "ivim_no_fit_fraction"]
text = "\n".join(f"{k}: {metrics[k]:.3g}" if isinstance(metrics[k], float) else f"{k}: {metrics[k]}" for k in keys if k in metrics)
ax[-1].axis("off"); ax[-1].text(0, 1, "metrics.json\n\n" + text, va="top", family="monospace", fontsize=8)
fig.suptitle("5 · Analysis: ADC and IVIM maps, image quality metrics (the phantom has no Brownian diffusion)",
             x=0.01, ha="left", fontsize=12)
fig.savefig(DOCS / "5_analysis.png", dpi=90); plt.close(fig)
print("wrote", sorted(p.name for p in DOCS.glob("*.png")))
