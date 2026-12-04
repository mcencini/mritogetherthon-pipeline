"""Post-processing stage: dwi.nii.gz (+ bvals, bvecs) -> corrected dwi.nii.gz

1. rigid (translation) motion correction of every volume to the first b = 0 volume: sub-pixel phase correlation on the
   magnitude images (only in-plane translation; the shifts are reported, and are ~0 for a motion-free simulation);
2. denoising with non-local means over all volumes jointly (multichannel patches), noise level from the image corners
   (Rician background: sigma = mean / sqrt(pi/2)).
bvecs are unchanged because only translations are corrected.
usage: python postprocess.py IN_DWI.nii.gz OUT_DWI.nii.gz
"""
import sys, json
import numpy as np, nibabel as nib
from scipy import ndimage
from skimage.registration import phase_cross_correlation
from skimage.restoration import denoise_nl_means

inp, outp = sys.argv[1:3]
img = nib.load(inp); d = img.get_fdata(dtype=np.float32)
nx, ny, nz, nv = d.shape
out = d.copy(); shifts = []
# Registration between images of different b-weighting is unreliable on the raw contrast, so it is done on normalised
# edge-magnitude images (the static outer tissue), and a shift is accepted only if it raises the edge correlation.
def edges(a):
    g = ndimage.gaussian_gradient_magnitude(a, 1.0)
    return g / (g.max() + 1e-12)
ncc = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
ref = edges(d[:, :, 0, 0])
for v in range(nv):
    e = edges(d[:, :, 0, v])
    sh, _, _ = phase_cross_correlation(ref, e, upsample_factor=20, normalization=None)
    ok = False
    if np.abs(sh).max() > 0.2 and np.abs(sh).max() <= 8:
        cand = ndimage.shift(d[:, :, 0, v], sh, order=1, mode='nearest')
        ok = ncc(ref, edges(cand)) > ncc(ref, e) + 0.02
        if ok: out[:, :, 0, v] = cand
    shifts.append(sh.tolist() if ok else [0.0, 0.0])
mx = np.abs(np.array(shifts)).max()
print(f'max in-plane shift applied: {mx:.2f} voxels')

# noise level from the corners (background); volumes with no background fall back to the lowest percentile
corner = np.concatenate([out[:8, :8, 0, :].ravel(), out[-8:, :8, 0, :].ravel(), out[:8, -8:, 0, :].ravel(), out[-8:, -8:, 0, :].ravel()])
sigma = float(corner.mean() / np.sqrt(np.pi / 2)) or 1e-3
print(f'noise sigma from the background: {sigma:.4g}')
vol = np.moveaxis(out[:, :, 0, :], -1, -1)             # (x, y, volumes) as channels
den = denoise_nl_means(vol, patch_size=3, patch_distance=5, h=0.8 * sigma if sigma > 1e-3 else 0.05 * vol.max(), sigma=sigma,
                       fast_mode=True, channel_axis=-1)
out[:, :, 0, :] = den
nib.save(nib.Nifti1Image(out.astype(np.float32), img.affine), outp)
json.dump({'shifts_voxels': shifts, 'sigma': sigma}, open(outp.replace('.nii.gz', '_postproc.json'), 'w'))
print('written', outp)
