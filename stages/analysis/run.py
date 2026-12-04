"""Fit mono-exponential ADC and report quality metrics for the simulated DWI."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.optimize import minimize_scalar


def fit_voxel(bvals, signal):
    # For a fixed ADC, S0 has a closed-form least-squares solution.
    def prediction(adc):
        basis = np.exp(-bvals * adc)
        return basis * (signal @ basis) / (basis @ basis)

    def loss(adc):
        return np.mean((signal - prediction(adc)) ** 2)

    result = minimize_scalar(loss, bounds=(0, 0.02), method="bounded",
                             options={"xatol": 1e-8})
    if not result.success:
        return np.nan, np.nan
    adc = min((0, result.x, 0.02), key=loss)
    return adc, np.sqrt(loss(adc)) / signal[bvals == 0].mean()


def run(input_dir, sequence_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    image = nib.load(input_dir / "dwi.nii.gz")
    data = image.get_fdata()
    bvals = np.loadtxt(sequence_dir / "bvals", ndmin=1)
    bvecs = np.loadtxt(sequence_dir / "bvecs", ndmin=2)
    if data.shape[-1] != len(bvals) or bvecs.shape != (3, len(bvals)):
        raise ValueError("DWI and gradient table have different lengths")
    b0 = data[..., bvals == 0].mean(axis=-1)
    mask = b0 > 0.2 * np.percentile(b0, 99)
    if not mask.any():
        raise ValueError("No foreground voxels for ADC fitting")
    fits = np.asarray([fit_voxel(bvals, signal) for signal in data[mask]])
    adc = np.full(b0.shape, np.nan, dtype=np.float32)
    adc[mask] = fits[:, 0]
    valid = fits[np.isfinite(fits).all(axis=1)]
    if not len(valid):
        raise ValueError("No ADC fits converged")

    header = image.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(adc, image.affine, header), output / "adc.nii.gz")
    bmax_signal = data[..., bvals == bvals.max()].mean(axis=-1)
    metrics = {
        "volumes": len(bvals),
        "foreground_voxels": int(mask.sum()),
        "adc_fitted_voxels": len(valid),
        "median_adc_mm2_s": float(np.median(valid[:, 0])),
        "median_fit_rmse_over_b0": float(np.median(valid[:, 1])),
        "mean_highest_b_signal_over_b0": float(bmax_signal[mask].mean() / b0[mask].mean()),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    panel = axes[0].imshow(adc[:, :, 0].T * 1000, origin="lower", cmap="viridis",
                          vmin=0, vmax=max(1., np.percentile(valid[:, 0] * 1000, 98)))
    axes[0].set_title("Directional ADC")
    axes[0].set_axis_off()
    fig.colorbar(panel, ax=axes[0], shrink=0.8, label="10⁻³ mm²/s")
    axes[1].plot(bvals, data[mask].mean(axis=0) / b0[mask].mean(), "o-")
    axes[1].set(xlabel="b (s/mm²)", ylabel="Mean signal / mean b = 0", title="Foreground DWI signal")
    fig.savefig(output / "analysis.png", dpi=150)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
