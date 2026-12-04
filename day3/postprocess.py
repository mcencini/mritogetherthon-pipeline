#!/usr/bin/env python3
"""Team 16, Day 3 postprocessing stage: dwi.nii.gz -> motion-corrected, denoised dwi.nii.gz

Reads dwi.nii.gz, bvals, bvecs (stage 3); writes dwi.nii.gz in the same format (shape, affine,
float32, finite values, the volumes in the order of bvals). The bvecs are not changed: only in-plane
translations are applied, which do not rotate the diffusion directions.

1. Motion correction (breathing, 5 mm; fetal kicks), all volumes to the b = 0 frame.
   The contrast changes from volume to volume (b = 0 ... 350 s/mm^2, and blood-filled spaces that
   vanish at low b), so intensity metrics are biased by the contrast drop. By default (`grad-pc`) we
   register the *gradient magnitude* of the images (edges stay, contrast scale does not: every map
   is normalised to its 99th percentile), with sub-pixel phase correlation (combining Rebekka's
   `pc_dy` from day3/moco-phantom with Z.S.'s `grad_mag` + `phase_cross_correlation`). Two passes:
   the first against the b = 0 volume, the second against the mean of the aligned gradient maps,
   anchored to b = 0. Intensity phase correlation (`pc`) and SimpleITK Mattes mutual information
   (`mi`) are available for comparison via `--moco-method`. Rigid translation removes global
   breathing and kick offsets without distorting the diffusion attenuation curve.

2. Edge-preserving denoising (default: noise-adaptive Non-Local Means, `nlm`, from Rebekka's
   day3/ivim-denoise-fit, parameterised by the background Rayleigh noise sigma). On the KomaMRI
   placenta phantom, Rayleigh-driven NLM keeps >99 % of edge signal with <0.1 % mean-curve bias
   while adapting automatically to thermal noise; Total Variation (`tv`, Chambolle) and
   edge-corrected masked Gaussian (`masked-gauss`) are also available. Outside the tissue mask the
   data are left untouched, so stage 5 estimates unaltered background Rayleigh noise. MP-PCA is
   deliberately never used.

usage: python postprocess.py --dwi dwi_recon.nii.gz --bvals bvals --bvecs bvecs --out dwi.nii.gz
                             [--denoise nlm|tv|masked-gauss|none] [--moco-method grad-pc|pc|mi]
                             [--sigma 0.8] [--max-shift 12] [--no-moco]
                             [--shifts shifts.csv] [--png overview.png]
"""

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

RAYLEIGH = 0.655


# ----------------------------------------------------------------------------- mask
def tissue_mask(dwi, bvals=None, frac=0.10):
    """Tissue mask of a (x, y, z, volumes) magnitude series from the lowest-b (b = 0) volume:
    above `frac` of its 99th percentile, closed (2 px), largest connected piece, holes filled
    in-plane (matches Day 4 body_mask so outer tissue does not leak into background noise)."""
    b0_idx = int(np.argmin(bvals)) if bvals is not None else 0
    ref = dwi[..., b0_idx]
    out = np.zeros(ref.shape, bool)
    thr = frac * np.percentile(ref, 99)
    for z in range(ref.shape[2]):
        m = ref[:, :, z] > thr
        if m.any():
            m = ndimage.binary_closing(m, iterations=2)
        lbl, n = ndimage.label(m)
        if n > 1:
            m = lbl == (np.argmax(np.bincount(lbl.ravel())[1:]) + 1)
        out[:, :, z] = ndimage.binary_fill_holes(m)
    return out


# --------------------------------------------------------------------------- motion
def grad_mag(img, sigma=1.0):
    """Contrast-invariant edge map: gradient magnitude, normalised to its 99th percentile."""
    g = ndimage.gaussian_gradient_magnitude(img.astype(float), sigma)
    return g / (np.percentile(g, 99) + 1e-12)


def phase_shift_2d(ref, mov, upsample=20):
    """Shift (dx, dy) in pixels to apply to `mov` to register it with `ref` (ndimage.shift(mov, d),
    matching skimage.registration.phase_cross_correlation), and the normalised cross-correlation
    peak height (0..1) as confidence. Uses a Hann window and sub-pixel DFT refinement."""
    nx, ny = ref.shape
    win = np.outer(np.hanning(nx), np.hanning(ny))
    fr = np.fft.fft2((ref - ref.mean()) * win)
    fm = np.fft.fft2((mov - mov.mean()) * win)
    cross = fr * np.conj(fm)
    cross /= np.abs(cross) + 1e-3 * np.abs(cross).max() + 1e-20
    cc = np.fft.ifft2(cross).real
    px, py = np.unravel_index(np.argmax(cc), cc.shape)
    conf = float(cc[px, py])
    px = px - nx if px > nx // 2 else px
    py = py - ny if py > ny // 2 else py
    off = np.arange(-1.5 * upsample, 1.5 * upsample + 1) / upsample
    kx, ky = np.fft.fftfreq(nx) * nx, np.fft.fftfreq(ny) * ny
    ex = np.exp(2j * np.pi * np.outer(off + px, kx) / nx)
    ey = np.exp(2j * np.pi * np.outer(ky, off + py) / ny)
    fine = (ex @ cross @ ey).real
    ix, iy = np.unravel_index(np.argmax(fine), fine.shape)
    return np.array([px + off[ix], py + off[iy]], dtype=float), conf


def _phase_shift(ref, mov, upsample=20):
    """Use skimage phase_cross_correlation when installed (with peak confidence from phase_shift_2d),
    falling back seamlessly to pure-NumPy phase_shift_2d otherwise."""
    d_np, conf = phase_shift_2d(ref, mov, upsample=upsample)
    try:
        from skimage.registration import phase_cross_correlation
        shift, _, _ = phase_cross_correlation(ref, mov, upsample_factor=upsample)
        return np.asarray(shift, dtype=float), conf
    except ImportError:
        return d_np, conf


def _mi_shift(ref, mov):
    """2D translation via SimpleITK Mattes Mutual Information (from day3/moco-phantom/moco_phantom_Reb)."""
    import SimpleITK as sitk
    f = sitk.GetImageFromArray(ref.astype(np.float32))
    m = sitk.GetImageFromArray(mov.astype(np.float32))
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4, numberOfIterations=200)
    reg.SetInitialTransform(sitk.TranslationTransform(2))
    reg.SetInterpolator(sitk.sitkLinear)
    off = reg.Execute(f, m).GetOffset()  # SimpleITK (col=y, row=x)
    # Transform maps fixed -> moving: moving(r + off) ~ fixed(r), so shift to align moving is +off
    return np.array([off[1], off[0]], dtype=float), 1.0


def register_volumes(dwi, bvals, mask, max_shift=12.0, min_conf=0.02, slice_idx=None, method='grad-pc'):
    """In-plane translations (n_vol, 2) in pixels (x, y) that undo the motion, all volumes to the
    b = 0 volume; plus the peak confidences. Uses the central slice (or `slice_idx`) of the series."""
    z = dwi.shape[2] // 2 if slice_idx is None else slice_idx
    nv = dwi.shape[-1]
    if method == 'grad-pc':
        maps = [grad_mag(dwi[:, :, z, v]) for v in range(nv)]
    else:
        maps = [dwi[:, :, z, v].astype(float) for v in range(nv)]
    b0 = int(np.argmin(bvals))
    ref = maps[b0]
    shifts = np.zeros((nv, 2))
    conf = np.ones(nv)
    n_passes = 1 if method == 'mi' else 2
    for p in range(n_passes):
        for v in range(nv):
            if method == 'mi':
                d, conf[v] = _mi_shift(ref, maps[v])
            else:
                d, conf[v] = _phase_shift(ref, maps[v])
            shifts[v] = d
        bad = (np.abs(shifts).max(axis=1) > max_shift) | (conf < min_conf)
        shifts[bad] = 0.0
        if p == 0 and n_passes == 2:
            aligned = [ndimage.shift(m, s, order=1, mode='nearest') for m, s in zip(maps, shifts)]
            ref = np.mean(aligned, axis=0)
    shifts -= shifts[b0]  # anchor to the b = 0 frame
    return shifts, conf


def apply_shifts(dwi, shifts):
    out = np.empty_like(dwi)
    for v in range(dwi.shape[-1]):
        for z in range(dwi.shape[2]):
            out[:, :, z, v] = ndimage.shift(dwi[:, :, z, v], shifts[v], order=3, mode='nearest')
    return np.clip(out, 0, None)  # magnitude data


# -------------------------------------------------------------------------- denoise
def background_sigma(dwi, mask):
    """Rayleigh noise sigma from the background (never MP-PCA): median of the per-volume background
    std / 0.655, background = outside the mask dilated by 2 pixels in-plane."""
    bg = ~np.stack([ndimage.binary_dilation(mask[..., z], iterations=2) for z in range(mask.shape[2])], -1)
    if bg.sum() < 20:
        return 0.0
    return float(np.median([dwi[..., v][bg].std() for v in range(dwi.shape[-1])]) / RAYLEIGH)


def denoise_masked_gauss(dwi, mask, sigma=0.8):
    """Edge-corrected Gaussian: normalised convolution inside the mask, data untouched outside."""
    out = dwi.copy()
    den = np.stack([ndimage.gaussian_filter(mask[..., z].astype(float), sigma) for z in range(mask.shape[2])], -1)
    for v in range(dwi.shape[-1]):
        num = np.stack([ndimage.gaussian_filter(dwi[..., z, v] * mask[..., z], sigma)
                        for z in range(mask.shape[2])], -1)
        sm = num / np.maximum(den, 1e-6)
        out[..., v] = np.where(mask, sm, dwi[..., v])
    return out


def _nlm_2d_numpy(img, h, sigma, patch_size=3, patch_distance=4):
    """Pure-NumPy fast 2D Non-Local Means fallback (matching skimage fast_mode patch distances)."""
    pad = patch_distance + patch_size // 2
    padded = np.pad(img, pad, mode='reflect')
    h2 = max(h * h, 1e-12)
    s2 = 2.0 * sigma * sigma
    acc = np.zeros_like(img, dtype=float)
    wsum = np.zeros_like(img, dtype=float)
    nx, ny = img.shape
    c0 = padded[pad:pad + nx, pad:pad + ny]
    for dx in range(-patch_distance, patch_distance + 1):
        for dy in range(-patch_distance, patch_distance + 1):
            shifted = padded[pad + dx:pad + dx + nx, pad + dy:pad + dy + ny]
            diff2 = (c0 - shifted) ** 2
            dist2 = ndimage.uniform_filter(diff2, size=patch_size, mode='reflect')
            w = np.exp(-np.maximum(dist2 - s2, 0.0) / h2)
            acc += w * shifted
            wsum += w
    return acc / np.maximum(wsum, 1e-12)


def _tv_2d_numpy(img, weight=0.02, n_iter=25):
    """Pure-NumPy 2D Chambolle dual projection Total Variation denoising fallback."""
    px = np.zeros_like(img, dtype=float)
    py = np.zeros_like(img, dtype=float)
    tau = 0.25
    for _ in range(n_iter):
        div = np.zeros_like(img, dtype=float)
        div[:-1, :] += px[:-1, :]
        div[1:, :] -= px[:-1, :]
        div[:, :-1] += py[:, :-1]
        div[:, 1:] -= py[:, :-1]
        u = img + weight * div
        gx = np.zeros_like(img, dtype=float)
        gy = np.zeros_like(img, dtype=float)
        gx[:-1, :] = u[1:, :] - u[:-1, :]
        gy[:, :-1] = u[:, 1:] - u[:, :-1]
        norm = np.maximum(1.0, np.hypot(px + tau * gx, py + tau * gy))
        px = (px + tau * gx) / norm
        py = (py + tau * gy) / norm
    div = np.zeros_like(img, dtype=float)
    div[:-1, :] += px[:-1, :]
    div[1:, :] -= px[:-1, :]
    div[:, :-1] += py[:, :-1]
    div[:, 1:] -= py[:, :-1]
    return img + weight * div


def denoise_edge_preserving(dwi, mask, method, sigma_noise):
    """Edge-preserving denoising (NLM or Chambolle TV) inside `mask`; background untouched."""
    try:
        from skimage.restoration import denoise_nl_means, denoise_tv_chambolle
        has_skimage = True
    except ImportError:
        has_skimage = False

    out = dwi.copy()
    sc = float(max(dwi[mask].max(), 1e-6)) if mask.any() else float(max(dwi.max(), 1e-6))
    s = max(sigma_noise / sc, 1e-4)
    for v in range(dwi.shape[-1]):
        for z in range(dwi.shape[2]):
            img = dwi[:, :, z, v] / sc
            if method == 'nlm':
                if has_skimage:
                    den = denoise_nl_means(img, h=0.8 * s, sigma=s, patch_size=3, patch_distance=4, fast_mode=True)
                else:
                    den = _nlm_2d_numpy(img, h=0.8 * s, sigma=s, patch_size=3, patch_distance=4)
            else:
                if has_skimage:
                    den = denoise_tv_chambolle(img, weight=0.02)
                else:
                    den = _tv_2d_numpy(img, weight=0.02)
            out[:, :, z, v] = np.where(mask[:, :, z], sc * den, dwi[:, :, z, v])
    return np.clip(out, 0, None)


# ------------------------------------------------------------------------ overview
def save_overview(before, after, shifts, vox, bvals, path, denoise='nlm'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    z = before.shape[2] // 2
    n = before.shape[-1]
    ref_v = 1 if n > 1 else 0
    vmax = float(np.percentile(after[:, :, z, ref_v], 99.5)) or float(after[:, :, z, 0].max()) or 1.0

    fig, axs = plt.subplots(3, n, figsize=(2.4 * n, 5.4), squeeze=False)
    for v in range(n):
        im0 = before[:, :, z, v].T
        im1 = after[:, :, z, v].T
        diff = np.abs(im1 - im0)
        dy_mm = shifts[v, 1] * vox[1]

        axs[0, v].imshow(im0, cmap='gray', origin='lower', vmin=0, vmax=vmax)
        axs[0, v].set_title(f'b = {bvals[v]:g}\nΔy = {dy_mm:+.1f} mm', fontsize=9)
        axs[1, v].imshow(im1, cmap='gray', origin='lower', vmin=0, vmax=vmax)
        axs[2, v].imshow(diff, cmap='magma', origin='lower', vmin=0, vmax=0.5 * vmax)
        for r in range(3):
            axs[r, v].set_xticks([])
            axs[r, v].set_yticks([])

    axs[0, 0].set_ylabel('Before (Stage 3)', fontsize=9)
    axs[1, 0].set_ylabel(f'After (moco + {denoise})', fontsize=9)
    axs[2, 0].set_ylabel('|After − Before|', fontsize=9)
    fig.suptitle('Stage 4 Postprocessing: Contrast-Invariant Motion Correction & Edge-Preserving Denoising',
                 fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------------------ main
def postprocess(dwi, bvals, denoise='nlm', sigma=0.8, moco=True, max_shift=12.0, moco_method='grad-pc'):
    """(x, y, z, volumes) magnitude series -> (corrected series, shifts in pixels, mask)."""
    mask = tissue_mask(dwi, bvals)
    shifts = np.zeros((dwi.shape[-1], 2))
    out = dwi
    if moco:
        shifts, _ = register_volumes(dwi, bvals, mask, max_shift=max_shift, method=moco_method)
        out = apply_shifts(dwi, shifts)
        mask = tissue_mask(out, bvals)  # mask of the aligned series
    if denoise == 'masked-gauss':
        out = denoise_masked_gauss(out, mask, sigma)
    elif denoise in ('nlm', 'tv'):
        out = denoise_edge_preserving(out, mask, denoise, background_sigma(out, mask))
    return out.astype(np.float32), shifts, mask


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dwi', type=Path, required=True)
    ap.add_argument('--bvals', type=Path, required=True)
    ap.add_argument('--bvecs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True, help='corrected dwi.nii.gz')
    ap.add_argument('--denoise', choices=['nlm', 'tv', 'masked-gauss', 'none'], default='nlm')
    ap.add_argument('--moco-method', choices=['grad-pc', 'pc', 'mi'], default='grad-pc')
    ap.add_argument('--sigma', type=float, default=0.8, help='masked Gaussian width in pixels')
    ap.add_argument('--max-shift', type=float, default=12.0, help='largest plausible shift, pixels')
    ap.add_argument('--no-moco', action='store_true')
    ap.add_argument('--shifts', type=Path, help='write the applied shifts (pixels and mm) as csv')
    ap.add_argument('--png', type=Path, help='overview figure: before, after, and |difference|')
    args = ap.parse_args(argv)

    img = nib.load(str(args.dwi))
    data = np.asarray(img.dataobj, dtype=np.float64)
    bvals = np.loadtxt(args.bvals, ndmin=1)
    bvecs = np.loadtxt(args.bvecs, ndmin=2)
    if data.ndim != 4 or data.shape[-1] != len(bvals) or bvecs.shape != (3, len(bvals)):
        sys.exit(f'{args.dwi}: shape {data.shape}, but {len(bvals)} b-values and bvecs {bvecs.shape}')

    out, shifts, mask = postprocess(data, bvals, args.denoise, args.sigma,
                                    not args.no_moco, args.max_shift, args.moco_method)
    if out.shape != data.shape or not np.isfinite(out).all():
        sys.exit('postprocessing produced a different shape or non-finite values')

    vox = np.sqrt((img.affine[:3, :3] ** 2).sum(axis=0))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    new = nib.Nifti1Image(out, img.affine, img.header)
    new.set_data_dtype(np.float32)
    nib.save(new, str(args.out))
    print(f'wrote {args.out}: {" x ".join(map(str, out.shape))}, mask {int(mask.sum())} voxels, '
          f'denoise {args.denoise}, moco {"off" if args.no_moco else args.moco_method}')
    for v, (s, b) in enumerate(zip(shifts, bvals)):
        print(f'  volume {v} (b = {b:g}): shift x {s[0]:+.2f}, y {s[1]:+.2f} px = '
              f'{s[0] * vox[0]:+.2f}, {s[1] * vox[1]:+.2f} mm')
    if args.shifts:
        args.shifts.parent.mkdir(parents=True, exist_ok=True)
        with open(args.shifts, 'w') as fh:
            fh.write('volume,b,dx_px,dy_px,dx_mm,dy_mm\n')
            for v, (s, b) in enumerate(zip(shifts, bvals)):
                fh.write(f'{v},{b:g},{s[0]:.3f},{s[1]:.3f},{s[0] * vox[0]:.3f},{s[1] * vox[1]:.3f}\n')
    if args.png:
        save_overview(data, out, shifts, vox, bvals, args.png, denoise=args.denoise)
        print(f'wrote {args.png}')


if __name__ == '__main__':
    main()
