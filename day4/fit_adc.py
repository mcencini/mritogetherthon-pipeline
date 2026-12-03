"""Fit directional ADC on the Day 3 single-direction DWI in the TogetherThon environment."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

ADC_MAX = 0.01


def fit_signals(signal, bvals):
    """Fit S = S0 exp(-b ADC) in signal space, with S0 profiled out."""
    def objective(adc):
        basis = np.exp(-adc[:, None] * bvals[None, :])
        dot = np.sum(signal * basis, axis=1)
        norm = np.sum(basis * basis, axis=1)
        return dot * dot / norm

    low = np.zeros(signal.shape[0])
    high = np.full(signal.shape[0], ADC_MAX)
    for _ in range(38):
        left = (2 * low + high) / 3
        right = (low + 2 * high) / 3
        step_right = objective(left) < objective(right)
        low = np.where(step_right, left, low)
        high = np.where(step_right, high, right)
    adc = (low + high) / 2
    basis = np.exp(-adc[:, None] * bvals[None, :])
    s0 = np.sum(signal * basis, axis=1) / np.sum(basis * basis, axis=1)
    residual = np.sqrt(np.mean((signal - s0[:, None] * basis) ** 2, axis=1)) / s0
    return adc, residual


def run(input_dir, output_dir, mask_fraction):
    if not 0 < mask_fraction < 1:
        raise ValueError("The b = 0 mask fraction must be strictly between 0 and 1.")
    image = nib.load(input_dir / "dwi.nii.gz")
    data = image.get_fdata(dtype=np.float32)
    bvals = np.loadtxt(input_dir / "bvals", ndmin=1)
    bvecs = np.loadtxt(input_dir / "bvecs", ndmin=2)
    if data.ndim != 4 or bvals.shape != (data.shape[3],) or bvecs.shape != (3, data.shape[3]):
        raise ValueError("Input must be 4D with one b-value and one b-vector per volume.")
    if not np.isfinite(bvals).all() or not np.isfinite(bvecs).all() or np.any(bvals < 0):
        raise ValueError("Invalid b-values or diffusion directions.")
    is_b0 = bvals == 0
    if not np.any(is_b0) or len(np.unique(bvals[~is_b0])) < 2:
        raise ValueError("Expected a b = 0 volume and at least two nonzero b-values.")
    if (not np.allclose(bvecs[:, is_b0], 0, atol=1e-4)
        or not np.allclose(abs(bvecs[0, ~is_b0]), 1, atol=1e-4)
        or not np.allclose(bvecs[1:, ~is_b0], 0, atol=1e-4)):
        raise ValueError("This ADC_x fitter expects all diffusion directions along the x axis.")

    baseline = np.mean(data[..., is_b0], axis=-1)
    positive = baseline[np.isfinite(baseline) & (baseline > 0)]
    if not positive.size:
        raise ValueError("The b = 0 volumes contain no positive finite signal.")
    threshold = mask_fraction * float(np.percentile(positive, 99))
    support = baseline >= threshold
    fit_mask = support & np.all(np.isfinite(data) & (data >= 0), axis=-1)
    if not fit_mask.any():
        raise ValueError("No valid voxel remains in the b = 0 signal mask.")

    fitted_signal = data[fit_mask].astype(np.float64)
    adc, residual = fit_signals(fitted_signal, bvals)
    # Measure sensitivity to omitting each nonzero b-value; keep both references.
    shells = np.unique(bvals[~is_b0])
    leave_one_out = []
    if len(shells) >= 3:
        for b in shells:
            retained = bvals != b
            reduced_adc, _ = fit_signals(fitted_signal[:, retained], bvals[retained])
            leave_one_out.append(reduced_adc)
    adc_range = np.ptp(leave_one_out, axis=0) if leave_one_out else None
    pixels = np.full(data.shape[:3], np.nan, dtype=np.float32)
    pixels[fit_mask] = adc
    header = image.header.copy()
    header.set_data_dtype(np.float32)
    result = nib.Nifti1Image(pixels, image.affine, header)
    result.header["descrip"] = b"Directional ADC x (mm2/s); NaN outside fit"
    metrics = {
        "adc_model": "ADC_x, monoexponential with fitted S0",
        "adc_units": "mm^2/s",
        "n_volumes": int(data.shape[3]),
        "n_b0_volumes": int(is_b0.sum()),
        "b_values_s_mm2": " ".join(f"{b:g}" for b in bvals),
        "signal_mask_rule": "fraction of the 99th percentile of positive mean b=0 signal",
        "signal_mask_fraction": mask_fraction,
        "signal_mask_threshold": threshold,
        "n_signal_mask_voxels": int(support.sum()),
        "n_fitted_voxels": int(fit_mask.sum()),
        "fitted_fraction_in_signal_mask": float(fit_mask.sum() / support.sum()),
        "adc_median_mm2_s": float(np.median(adc)),
        "adc_p95_mm2_s": float(np.percentile(adc, 95)),
        "median_signal_rmse_over_fitted_s0": float(np.median(residual)),
        "p95_signal_rmse_over_fitted_s0": float(np.percentile(residual, 95)),
        "fraction_adc_at_zero_bound": float(np.mean(adc < 1e-7)),
        "fraction_adc_at_upper_bound": float(np.mean(adc > ADC_MAX - 1e-7)),
        "adc_upper_bound_mm2_s": ADC_MAX,
    }
    if int(is_b0.sum()) >= 2:
        references = fitted_signal[:, is_b0]
        relative_spread = np.ptp(references, axis=1) / references.mean(axis=1)
        metrics["b0_repeat_median_relative_spread"] = float(np.median(relative_spread))
        metrics["b0_repeat_p95_relative_spread"] = float(np.percentile(relative_spread, 95))
    if adc_range is not None:
        metrics["leave_one_b_out_median_adc_range_mm2_s"] = float(np.median(adc_range))
        metrics["leave_one_b_out_p95_adc_range_mm2_s"] = float(np.percentile(adc_range, 95))
    output_dir.mkdir(parents=True, exist_ok=True)
    nib.save(result, output_dir / "adc.nii.gz")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--mask-fraction", type=float, default=0.20)
    args = parser.parse_args()
    print(json.dumps(run(args.input_dir, args.output_dir, args.mask_fraction), indent=2))
