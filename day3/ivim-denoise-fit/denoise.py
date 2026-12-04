"""Denoise the Day 2 DWI with spatial NLM weights shared across b-values."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.restoration import denoise_nl_means

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "day2-motion-correction"))

from correct_day2_dwi_independent import CENTRAL_SLICE, tissue_mask
from denoise_fit_helpers import robust_sigma, uniform_region, noise_from_neighbours

CASES = ("flow_only", "flow_breathing", "all_motion")


def relative_rmse(reference, candidate, mask):
    reference = reference[mask].astype(float)
    candidate = candidate[mask].astype(float)
    scale = np.maximum(np.sqrt(np.mean(reference**2, axis=0)), np.finfo(float).eps)
    return 100 * np.sqrt(np.mean((candidate - reference)**2, axis=0)) / scale


def filter_volumes(data, mask, region, b0_pair):
    first, second = b0_pair
    sigma = robust_sigma((data[..., first] - data[..., second])[region]) / np.sqrt(2)
    if not np.isfinite(sigma):
        raise ValueError("Too few voxels to estimate a noise scale from the b0 repeats")
    filtered = data.copy()
    if sigma > np.finfo(data.dtype).eps * np.max(np.abs(data[mask])):
        # Extend the mask for patch comparisons and write back only its interior.
        nearest = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
        filled = data[tuple(nearest)]
        joint = denoise_nl_means(filled, patch_size=3, patch_distance=3, h=0.8 * sigma,
                                sigma=sigma, fast_mode=True, preserve_range=True, channel_axis=-1)
        filtered[mask] = joint[mask]
    return filtered, sigma


def plot_comparison(before, after, mask, title, path):
    points = np.argwhere(mask)
    lo = np.maximum(points.min(axis=0) - 4, 0)
    hi = np.minimum(points.max(axis=0) + 5, mask.shape)
    crop = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    before, after, local_mask = before[crop], after[crop], mask[crop]
    delta = before - after
    vmax = np.percentile(before[local_mask], 99.5)
    limit = max(np.percentile(np.abs(delta[local_mask]), 98), 1.e-6)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), layout="constrained")
    for ax, name, data in zip(axes[:2], ("Input", "After joint NLM"), (before, after)):
        img = ax.imshow(data.T, cmap="gray", origin="lower", vmin=0, vmax=vmax)
        ax.set_title(name)
    residual = axes[2].imshow(np.ma.array(delta, mask=~local_mask).T,
                              cmap="RdBu_r", origin="lower", vmin=-limit, vmax=limit)
    axes[2].set_title("Input − denoised")
    for ax in axes:
        ax.set_axis_off()
    fig.colorbar(img, ax=axes[:2], location="bottom", shrink=0.55, label="Magnitude")
    fig.colorbar(residual, ax=axes[2], location="bottom", shrink=0.80, extend="both",
                 label="Signed difference")
    fig.suptitle(title)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def rician_check(reference, mask, region, b0_pair, snr, seeds=range(42, 50)):
    signal = reference[mask]
    injected_sigma = float(np.median(signal[:, b0_pair[0]]) / snr)
    trials = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        noisy = reference.copy()
        noisy[mask] = np.hypot(signal + rng.normal(0, injected_sigma, signal.shape),
                               rng.normal(0, injected_sigma, signal.shape))
        filtered, estimated = filter_volumes(noisy, mask, region, b0_pair)
        before = relative_rmse(reference, noisy, mask)
        after = relative_rmse(reference, filtered, mask)
        trials.append({"seed": seed, "estimated_shared_sigma": float(estimated),
                       "nrmse_before_percent": before.tolist(), "nrmse_after_percent": after.tolist()})
    before = np.asarray([trial["nrmse_before_percent"] for trial in trials])
    after = np.asarray([trial["nrmse_after_percent"] for trial in trials])
    return {"nominal_b0_snr": snr, "injected_sigma": injected_sigma, "trials": trials,
            "improved_trials": int(np.count_nonzero(after.mean(axis=1) < before.mean(axis=1))),
            "mean_nrmse_before_percent": float(before.mean()),
            "mean_nrmse_after_percent": float(after.mean())}


def run_day2_denoising(repo, *, output_dir=None):
    """Save one denoised DWI per case, using only that run's spatial information."""
    repo = Path(repo)
    raw_root = repo / "day2/reconstruction/outputs"
    reference = repo / "day3/ivim-denoise-fit/inputs/flow_only"
    flow_only = reference if reference.is_dir() else raw_root / "flow_only"
    corrected_root = repo / "day3/results/day2_dwi_selective_moco"
    default_output = repo / "day3/results/day2_dwi_denoise"
    output = Path(output_dir).resolve() if output_dir is not None else default_output.resolve()
    if any(output.is_relative_to(path.resolve()) for path in (raw_root, corrected_root, reference)):
        raise ValueError("Write denoised results outside the reconstruction and motion-correction inputs")
    output.mkdir(parents=True, exist_ok=True)
    report = {"method": "Joint 2-D NLM across acquisition channels with h = 0.8 * sigma",
              "sigma_estimator": "Robust difference of two b0 repeats / sqrt(2), shared across volumes",
              "central_slice_zero_based": CENTRAL_SLICE, "cases": {}}
    rows = []
    for name in CASES:
        corrected = name != "flow_only"
        source = corrected_root / name if corrected else flow_only
        filename = "selected_correction.nii.gz" if corrected else "dwi.nii.gz"
        image = nib.load(source / filename)
        original = np.asanyarray(image.dataobj)
        bvals = np.loadtxt(source / "bvals", ndmin=1)
        bvecs = np.loadtxt(source / "bvecs", ndmin=2)
        if (original.ndim != 4 or original.shape[2] <= CENTRAL_SLICE
                or original.shape[-1] != len(bvals) or bvecs.shape != (3, len(bvals))
                or not np.isfinite(original).all()
                or not np.isfinite(bvals).all() or not np.isfinite(bvecs).all()):
            raise ValueError(f"Invalid DWI data or gradient table in {source}")

        data = original[:, :, CENTRAL_SLICE, :].astype(float)
        repeats = np.flatnonzero(bvals == 0)
        if len(repeats) < 2:
            raise ValueError(f"Two b0 acquisitions are needed to estimate shared noise in {source}")
        b0_pair = tuple(int(j) for j in repeats[:2])
        b0 = b0_pair[0]
        if corrected:
            with np.load(source / "screening_maps.npz") as maps:
                mask = maps["mask"].astype(bool)
        else:
            mask = tissue_mask(data[..., b0])
        if mask.shape != data.shape[:2] or not mask.any():
            raise ValueError(f"Invalid central slice mask in {source}")

        region = uniform_region(data[..., [b0]], mask)
        filtered, sigma = filter_volumes(data, mask, region, b0_pair)
        result = original.copy()
        result[:, :, CENTRAL_SLICE, :][mask] = filtered[mask]
        target = output / name
        target.mkdir(exist_ok=True)
        header = image.header.copy()
        header.set_data_dtype(result.dtype)
        nib.save(image.__class__(result, image.affine, header), target / "dwi_denoised.nii.gz")
        for sidecar in ("bvals", "bvecs"):
            shutil.copyfile(source / sidecar, target / sidecar)

        changes = relative_rmse(data, filtered, mask)
        report["cases"][name] = {"input": str((source / filename).relative_to(repo)),
                                 "b_values": bvals.tolist(), "roi_voxels": int(region.sum()),
                                 "shared_sigma_from_b0": float(sigma),
                                 "nrmse_to_input_percent": changes.tolist(),
                                 "mean_nrmse_to_input_percent": float(changes.mean())}
        rows.extend((name, j, float(b), float(sigma), float(c))
                    for j, (b, c) in enumerate(zip(bvals, changes), 1))
        j = int(np.argmax(bvals))
        plot_comparison(data[..., j], filtered[..., j], mask, f"{name}, b = {bvals[j]:g} s/mm²",
                        target / "denoise_comparison.png")
        if name == "flow_only":
            report["added_rician_checks"] = [rician_check(data, mask, region, b0_pair, snr)
                                             for snr in (30, 10)]

    (output / "denoise_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (output / "denoise_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("case", "volume_one_based", "b_s_mm2", "shared_b0_sigma_proxy",
                         "nrmse_to_input_percent"))
        writer.writerows(rows)
    return report


def run_single_dataset(input_dir, output_dir):
    """Denoise motion-corrected data; use a labelled spatial proxy for a single b0."""
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    if input_dir == output_dir:
        raise ValueError("Input and output directories must differ")
    image = nib.load(input_dir / "dwi.nii.gz")
    original = np.asarray(image.dataobj)
    bvals = np.loadtxt(input_dir / "bvals", ndmin=1)
    bvecs = np.loadtxt(input_dir / "bvecs", ndmin=2)
    if original.ndim != 4 or original.shape[2] not in (1, 5) or original.shape[3] != len(bvals) or bvecs.shape != (3, len(bvals)) or not np.isfinite(original).all():
        raise ValueError("Expected finite single- or five-slice DWI and matching gradients")
    b0s = np.flatnonzero(bvals == 0)
    if len(b0s) == 0:
        raise ValueError("At least one b=0 is required")
    slice_index = original.shape[2] // 2
    data = original[:, :, slice_index, :].astype(np.float64)
    screening = input_dir / "screening_maps.npz"
    if screening.is_file():
        with np.load(screening) as maps:
            mask = maps["mask"].astype(bool)
    else:
        mask = tissue_mask(data[..., b0s[0]])
    if mask.shape != data.shape[:2] or not mask.any():
        raise ValueError("Invalid tissue mask")
    region = uniform_region(data[..., [b0s[0]]], mask)
    if len(b0s) >= 2:
        filtered, sigma = filter_volumes(data, mask, region, tuple(b0s[:2]))
        estimator = "robust difference of b0 repeats / sqrt(2)"
    else:
        # A spatial variation proxy, NOT a calibrated receiver noise estimate.
        sigma = float(noise_from_neighbours(data[..., [b0s[0]]], region)[0])
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError("Insufficient uniform tissue to estimate spatial variation")
        estimator = "b0 neighbour-difference spatial variation proxy; includes structure/artifacts"
        filtered = data.copy()
        if sigma > np.finfo(data.dtype).eps * np.max(np.abs(data[mask])):
            nearest = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
            filled = data[tuple(nearest)]
            joint = denoise_nl_means(filled, patch_size=3, patch_distance=3,
                                    h=0.8 * sigma, sigma=sigma, fast_mode=True,
                                    preserve_range=True, channel_axis=-1)
            filtered[mask] = joint[mask]
    result = original.astype(np.float32, copy=True)
    result[:, :, slice_index, :] = filtered
    output_dir.mkdir(parents=True, exist_ok=True)
    header = image.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(result, image.affine, header), output_dir / "dwi.nii.gz")
    for name in ("bvals", "bvecs"):
        shutil.copyfile(input_dir / name, output_dir / name)
    changes = relative_rmse(data, filtered, mask)
    report = {"method": "joint 2-D NLM after motion correction", "sigma_proxy": sigma,
              "sigma_estimator": estimator, "slice_index": slice_index,
              "roi_voxels": int(region.sum()), "mask_voxels": int(mask.sum()),
              "nrmse_to_input_percent": changes.tolist()}
    (output_dir / "denoise_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_comparison(data[..., -1], filtered[..., -1], mask, "Denoising comparison", output_dir / "denoise_comparison.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--input-dir", type=Path, help="Single motion-corrected dataset directory")
    args = parser.parse_args()
    if args.input_dir:
        if not args.output_dir:
            parser.error("--input-dir requires --output-dir")
        run_single_dataset(args.input_dir, args.output_dir)
    else:
        run_day2_denoising(args.repo, output_dir=args.output_dir)
