"""MRI TogetherThon 2026 · Team 18 · post-processing stage (day 3): motion correction.

Reads IN/dwi.nii.gz, bvals, bvecs and writes OUT/dwi.nii.gz (stages/postprocessing/README.md): the same volumes,
motion-corrected, in the reconstruction stage's format, with copies of bvals and bvecs. An in-plane translation
and an in-plane non-rigid warp do not rotate the diffusion directions here, so bvecs are unchanged.

Every volume is registered to the first b = 0 volume, slice by slice, with the tools of the day 3 moco-phantom
hands-on (scikit-image):
  1. rigid: in-plane translation from the phase cross-correlation of the intensities (the mother's breathing);
  2. non-rigid: TV-L1 optical flow between the object outlines, filled and smoothed (the fetal kicks). Outlines,
     not intensities: diffusion weighting darkens the flow jets inside the placenta, and optical flow on
     intensities would take that contrast for motion.
No denoising: our simulation is noise-free. For measured data, a denoiser that needs many volumes (MP-PCA)
fits better on a scan with more than two.

Checked on our day 2 full-motion simulation against the phantom's true motion: check_moco.py.

Run in the TogetherThon container:  python postprocess_stage.py [IN [OUT]]
Defaults: IN = ../../day2/reconstruction/output, OUT = ./output; with one folder, IN = OUT.
"""
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.registration import optical_flow_tvl1, phase_cross_correlation
from skimage.transform import warp

HERE = Path(__file__).resolve().parent
OUTLINE_SIGMA = 2.0        # px, smoothing of the outlines for the optical flow
ATTACHMENT = 5             # TV-L1 data attachment: lower = smoother flow


def outline(img, frac=0.15):
    """The object's filled silhouette: identical at every b-value, whatever the flow does inside."""
    m = img > frac * np.percentile(img, 99.5)
    return ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=2))


def register(ref, mov):
    """Register a 2D slice `mov` to `ref`. Returns the corrected slice and the displacement (x, y, 2) in pixels:
    the corrected image at p is `mov` at p + displacement(p)."""
    shift = phase_cross_correlation(ref, mov, upsample_factor=20)[0]
    rigid = ndimage.shift(mov, shift, order=1, mode="nearest")
    a = ndimage.gaussian_filter(outline(ref).astype(float), OUTLINE_SIGMA)
    b = ndimage.gaussian_filter(outline(rigid).astype(float), OUTLINE_SIGMA)
    v, u = optical_flow_tvl1(a, b, attachment=ATTACHMENT)
    rows, cols = np.meshgrid(np.arange(ref.shape[0]), np.arange(ref.shape[1]), indexing="ij")
    corrected = warp(rigid, np.array([rows + v, cols + u]), mode="edge", preserve_range=True)
    return corrected, np.stack([v, u], axis=-1) - shift


def main():
    args = [Path(a).resolve() for a in sys.argv[1:3]]
    work = args[0] if args else HERE.parents[1] / "day2" / "reconstruction" / "output"
    out = args[1] if len(args) > 1 else (work if args else HERE / "output")
    img = nib.load(work / "dwi.nii.gz")
    data = np.asarray(img.dataobj, dtype=np.float32)
    bvals = np.atleast_1d(np.loadtxt(work / "bvals"))
    assert data.ndim == 4 and data.shape[3] == len(bvals), "dwi.nii.gz: x × y × z × volumes, one per b-value"
    reference = int(np.flatnonzero(bvals == 0)[0])

    corrected = data.copy()
    for z in range(data.shape[2]):
        ref = data[:, :, z, reference]
        if not ref.any():
            continue
        for v in range(data.shape[3]):
            if v == reference:
                continue
            corrected[:, :, z, v], disp = register(ref, data[:, :, z, v])
            mag = np.hypot(disp[..., 0], disp[..., 1])
            print(f"slice {z}, volume {v} (b = {bvals[v]:g}): mean displacement {mag[outline(ref)].mean():.2f} px, "
                  f"max {mag[outline(ref)].max():.2f} px")
    if not np.isfinite(corrected).all():
        raise ValueError("non-finite values after motion correction")

    out.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(corrected, img.affine, img.header), out / "dwi.nii.gz")
    if out != work:
        for name in ("bvals", "bvecs"):
            shutil.copyfile(work / name, out / name)
    print(f"wrote {out / 'dwi.nii.gz'} {corrected.shape}, reference volume {reference}")


if __name__ == "__main__":
    main()
