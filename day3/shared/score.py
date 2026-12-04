import numpy as np
from skimage.metrics import structural_similarity
import argparse
import nibabel as nib


def _validate_inputs(output, truth, mask):
    """Validate image shapes, mask, and numerical values."""
    output = np.asarray(output)
    truth = np.asarray(truth)
    mask = np.asarray(mask)

    if truth.ndim != 4:
        raise ValueError("Expected 4D truth: x, y, z, volumes.")

    if output.shape != truth.shape:
        raise ValueError("Output and truth shapes do not match.")

    if mask.shape != truth.shape[:3]:
        raise ValueError("Mask shape does not match the image.")

    if not np.isfinite(mask).all():
        raise ValueError("Mask contains NaN or infinite values.")

    mask = mask.astype(bool)

    if not mask.any():
        raise ValueError("The mask is empty.")

    if not np.isfinite(truth).all():
        raise ValueError("Truth contains NaN or infinite values.")

    if not np.isfinite(output).all():
        raise ValueError("Output contains NaN or infinite values.")

    return output, truth, mask


def masked_nrmse(output, truth, mask):
    """Return masked NRMSE, normalised by reference RMS."""
    output, truth, mask = _validate_inputs(output, truth, mask)

    reference = np.asarray(truth[mask], dtype=np.float64)
    estimated = np.asarray(output[mask], dtype=np.float64)

    denominator = np.sum(reference ** 2)

    if denominator <= 0:
        raise ValueError("Reference signal energy must be positive.")

    squared_error = np.sum((estimated - reference) ** 2)

    return float(np.sqrt(squared_error / denominator))


def masked_ssim_per_volume(output, truth, mask):
    """Return masked SSIM per volume for single-slice 4D data."""
    output, truth, mask = _validate_inputs(output, truth, mask)

    if truth.shape[2] != 1:
        raise ValueError("SSIM currently supports single-slice data only.")

    if min(truth.shape[:2]) < 7:
        raise ValueError("SSIM requires at least 7 pixels per in-plane axis.")

    slice_mask = mask[:, :, 0]
    values = []

    for volume in range(truth.shape[3]):
        reference = np.asarray(
            truth[:, :, 0, volume], dtype=np.float64
        )
        candidate = np.asarray(
            output[:, :, 0, volume], dtype=np.float64
        )

        # Use the reference range for every method.
        data_range = float(reference.max() - reference.min())

        if data_range <= 0:
            raise ValueError(
                f"Constant reference image at volume {volume}."
            )

        # Calculate local SSIM, then average inside the mask.
        _, ssim_map = structural_similarity(
            reference,
            candidate,
            data_range=data_range,
            win_size=7,
            full=True,
        )

        values.append(float(ssim_map[slice_mask].mean()))

    return np.asarray(values)


def parse_arguments():
    """Read input file paths from the command line."""
    parser = argparse.ArgumentParser(
        description="Evaluate denoised DWI images. IVIM scoring is pending."
    )

    parser.add_argument("--input", required=True, help="Method output NIfTI")
    parser.add_argument("--truth", required=True, help="Clean reference NIfTI")
    parser.add_argument("--mask", required=True, help="Evaluation mask NIfTI")
    parser.add_argument("--bvals", required=True, help="Matching b-values file")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    output_img = nib.load(args.input)
    truth_img = nib.load(args.truth)
    mask_img = nib.load(args.mask)

    output = output_img.get_fdata(dtype=np.float32)
    truth = truth_img.get_fdata(dtype=np.float32)
    mask_values = mask_img.get_fdata()
    bvals = np.loadtxt(args.bvals).reshape(-1)

    # Check shapes, numerical values, and geometry.
    output, truth, mask = _validate_inputs(output, truth, mask_values)

    if len(bvals) != truth.shape[3]:
        raise ValueError("bvals count does not match the volume count.")
    if not np.isfinite(bvals).all() or np.any(bvals < 0):
        raise ValueError("bvals must be finite and non-negative.")

    if not np.allclose(output_img.affine, truth_img.affine):
        raise ValueError("Output and truth geometry do not match.")
    if not np.allclose(mask_img.affine, truth_img.affine):
        raise ValueError("Mask and truth geometry do not match.")

    print("Input files loaded and checked.")
    print("Image shape:", truth.shape)
    print("Mask voxels:", mask.sum())
    print("Number of b-values:", len(bvals))



    # Score all volumes.
    nrmse_all = masked_nrmse(output, truth, mask)

    # Score measurements with b <= 200.
    low_b = bvals <= 200
    if not low_b.any():
        raise ValueError("No measurements with b <= 200.")

    nrmse_low_b = masked_nrmse(
        output[..., low_b],
        truth[..., low_b],
        mask,
    )

    # Average masked SSIM across volumes.
    ssim_values = masked_ssim_per_volume(output, truth, mask)

    print(f"NRMSE, all volumes: {nrmse_all:.6f}")
    print(f"NRMSE, b <= 200: {nrmse_low_b:.6f}")
    print(f"Mean masked SSIM: {ssim_values.mean():.6f}")
    print("IVIM scoring: not yet implemented.")