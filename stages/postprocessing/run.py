"""Align translations to the b=0 reference and denoise within a tissue mask."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation


def run(input_dir, sequence_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    image = nib.load(input_dir / "dwi.nii.gz")
    data = image.get_fdata(dtype=np.float32)[:, :, 0, :]
    bvals = np.loadtxt(sequence_dir / "bvals", ndmin=1)
    bvecs = np.loadtxt(sequence_dir / "bvecs", ndmin=2)
    if data.shape[-1] != len(bvals) or bvecs.shape != (3, len(bvals)):
        raise ValueError("DWI and gradient table have different lengths")
    reference = data[..., np.flatnonzero(bvals == 0)[0]]
    foreground = ndimage.binary_fill_holes(reference > 0.15 * np.percentile(reference, 99))

    fixed_smooth = ndimage.gaussian_filter(reference, 1)
    fixed_norm = fixed_smooth / np.linalg.norm(fixed_smooth)
    corrected = np.empty_like(data)
    weights = ndimage.gaussian_filter(foreground.astype(np.float32), 0.7)
    for idx, moving in enumerate(np.moveaxis(data, -1, 0)):
        # Smooth before registration and assess the shift on unit-norm images.
        moving_smooth = ndimage.gaussian_filter(moving, 1)
        moving_norm = moving_smooth / np.linalg.norm(moving_smooth)
        shift, _, _ = phase_cross_correlation(
            fixed_norm, moving_norm, upsample_factor=20, normalization=None,
        )
        aligned = moving
        if 0.25 <= np.linalg.norm(shift) <= 3:
            candidate = ndimage.shift(moving_norm, shift, order=1, mode="constant")
            if np.linalg.norm((candidate - fixed_norm)[foreground]) < 0.95 * np.linalg.norm(
                (moving_norm - fixed_norm)[foreground]
            ):
                aligned = ndimage.shift(moving, shift, order=1, mode="constant")
                print(f"Volume {idx}: applied translation {shift} pixels")
        smoothed = ndimage.gaussian_filter(np.where(foreground, aligned, 0), 0.7)
        corrected[..., idx] = aligned
        corrected[..., idx][foreground] = smoothed[foreground] / weights[foreground]

    nib.save(nib.Nifti1Image(corrected[:, :, None, :], image.affine, image.header),
             output / "dwi.nii.gz")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
    vmax = np.percentile(reference, 99)
    initial, final = data[..., -1], corrected[..., -1]
    for ax, plane, title in zip(axes[:2], (initial, final), ("Reconstructed", "Post-processed")):
        ax.imshow(plane.T, origin="lower", cmap="gray", vmin=0, vmax=vmax)
        ax.set_title(title)
    difference = final - initial
    limit = max(np.percentile(np.abs(difference[foreground]), 98), np.finfo(float).eps)
    panel = axes[2].imshow(difference.T, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
    axes[2].set_title("Post-processed − reconstructed")
    fig.colorbar(panel, ax=axes[2], shrink=0.65)
    for ax in axes:
        ax.set_axis_off()
    fig.suptitle(f"Post-processing · b = {bvals[-1]:g} s/mm²")
    fig.savefig(output / "postprocessing.png", dpi=150)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
