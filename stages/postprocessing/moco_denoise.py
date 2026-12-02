import glob
import os

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy import ndimage, optimize

DATA_DIR = os.path.expanduser("~/data/placenta-dwi")   # <-- change this if you unpacked the data elsewhere
hits = glob.glob(os.path.join(DATA_DIR, "**", "placenta_DWI.nii*"), recursive=True)
if len(hits) != 1:
    raise FileNotFoundError(f"Expected one placenta_DWI.nii(.gz) under {DATA_DIR}, found {len(hits)}: {hits}")

dwi = np.squeeze(nib.load(hits[0]).get_fdata())          # (x, y, b)
BVALS = np.array([0, 1, 3, 9, 18, 32, 54, 88, 110, 147, 180, 200, 230, 270, 300, 350, 400, 450, 500], float)  # s/mm²
mask = dwi[..., 0] > 0                                     # the placenta section: everything else is zero
ii, jj = np.where(mask)
box = (slice(ii.min() - 3, ii.max() + 4), slice(jj.min() - 3, jj.max() + 4))   # crop, for plots
print(f"data {dwi.shape}, {len(BVALS)} b-values, {mask.sum()} placenta voxels")

#----------------------------RIGID REGISTRATION----------------------------
from skimage.registration import phase_cross_correlation

fixed = dwi[:,:,0]
corrected_dwi = np.empty_like(dwi)
shifts = np.zeros((dwi.shape[-1], 2))

for k in range(dwi.shape[-1]):
    shifts[k] = phase_cross_correlation(fixed, dwi[:,:,k], upsample_factor=20)[0]
    corrected_dwi[:,:,k] = ndimage.shift(dwi[:,:,k], shift=shifts[k], order=1, mode="constant")


#----------------------------NON-RIGID REGISTRATION----------------------------    
from skimage.registration import optical_flow_tvl1
from skimage.transform import warp

fixed = corrected_dwi[:, :, 0].astype(np.float32)
coords = np.indices(fixed.shape, dtype=np.float32)

nonrigid_frames = []
corrected_all = corrected_dwi.copy()

flow_est = np.zeros((dwi.shape[-1], *fixed.shape,2), dtype=np.float32)

for k in nonrigid_frames:
    if k == 0:
        continue

    moving = corrected_dwi[:, :, k]
    flow = optical_flow_tvl1(fixed, moving)
    flow_est[k] = np.moveaxis(flow, 0, -1)

    corrected_all[:,:,k] = warp(dwi[:,:,k], coords+flow-shifts[k, :, None, None], order=1, mode="constant")



#----------------------------DENOISE----------------------------  