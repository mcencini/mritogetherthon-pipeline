import glob
import os

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy import ndimage, optimize


img = nib.load("/home/mri/team/stages/reconstruction/dwi.nii.gz") #(128, 64, 1, 6)
data = img.get_fdata(dtype=np.float32)
dwi = data[:, :, 0, :]
bvals = np.array([0, 600, 1200, 1500, 2000, 2500], dtype=float)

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


#---------------------------SAVE OUTPUTS----------------------------  

output_data = corrected_all[:, :, None, :].astype(np.float32)
output_dir = "/home/mri/team/stages/postprocessing"
os.makedirs(output_dir, exist_ok=True)
header = img.header.copy()
header.set_data_dtype(np.float32)

output = os.path.join(output_dir, "dwi.nii.gz")
nib.save( nib.Nifti1Image(output_data, img.affine, header),output,)

print("Saved:", output)
print("Shape:", output_data.shape)