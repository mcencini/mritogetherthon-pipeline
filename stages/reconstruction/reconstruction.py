import sys
sys.path.insert(0, "/home/mri/team/day2/reconstruction")

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import epi_recon as epi
from bart_io import bart

export_dir = "/home/mri/team/stages/reconstruction/exports"
bvals = np.loadtxt("/home/mri/team/stages/sequence/bvals")
images = []

for b in bvals[1:]:
    scan = epi.load_arrays(f"{export_dir}/pair_0_{b}.npz")
    baseline, diffusion = scan["raw"]

    kx_grid = epi.cartesian_kx(scan)
    ky, ny = scan["ky_idx"], int(scan["matrix_xy"][1])

    scan["gx_time_s"] = np.maximum.accumulate(scan["gx_time_s"])

    delay, error = epi.fit_b0(baseline, scan)
    kx = epi.adc_trajectory(scan, delay)
    fraction = np.isin(np.arange(ny), ky).mean()

    # Include b=0 only on the first iteration.
    volumes = (baseline, diffusion) if not images else (diffusion,)

    for echoes in volumes:
        corrected = epi.correct_native(echoes, scan["pol"], error)
        kspace = epi.regrid(corrected, kx, kx_grid, ky, ny)
        image = bart(["homodyne", "-C", "1", str(fraction)], kspace)
        images.append(np.abs(image).squeeze())

dwi = np.stack(images, axis=-1)[:, :, None, :]
print("Reconstructed shape:", dwi.shape)

nii = nib.Nifti1Image(dwi, affine=None)

output = "/home/mri/team/stages/reconstruction/dwi.nii.gz"
nib.save(nii, output)

print("Saved:", output)
