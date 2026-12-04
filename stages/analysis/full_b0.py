import nibabel as nib
import numpy as np
from scipy.optimize import minimize
import helpers.helpers as h
from tqdm import tqdm

BVALS = np.loadtxt("/home/mri/team/stages/sequence/bvals", dtype=int, ndmin=1)  # s/mm²
FILE = "/home/mri/team/stages/postprocessing/dwi.nii.gz"
dwi = np.squeeze(nib.load(FILE).get_fdata())  # (x, y, b)

h.SNR = 30
h.BOUNDS = [(10, 1000), (0.00001, 0.1)]
h.BOUNDS_2C = [(0, 1), (10, 1000), (0.005, 0.5), (10, 1000), (0.00001, 0.005)]
# the parameters differ by orders of magnitude, so the optimiser works on scaled parameters
h.SCALE_2C = np.array([1, 100, 0.1, 100, 0.001])
h.OBJECTIVE = "rician"

objective = h.make_objective(h.OBJECTIVE, sigma=1 / h.SNR)

mask = dwi[..., 0] > 200  # the placenta section: everything else is zero
ii, jj = np.where(mask)


results = np.zeros([len(ii),5])
for n, (i, j) in tqdm(enumerate(zip(ii, jj)), total=len(ii), desc="Fitting voxels"):
    res1 = minimize(objective, x0=[500,0.003], args=(dwi[i,j,:], BVALS), method="L-BFGS-B", bounds=h.BOUNDS)
    res2 = h.fit_2c(dwi[i,j,:], BVALS, *res1.x)
    results[n] = res2.x

mp = np.zeros([dwi.shape[0], dwi.shape[1], 1, 5])
mp[ii, jj, 0, :] = results

nii = nib.Nifti1Image(mp, affine=None)

output = "/home/mri/team/stages/analysis/adc_full.nii.gz"
nib.save(nii, output)
