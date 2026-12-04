import nibabel as nib
import numpy as np
from scipy.optimize import minimize
import helpers as h

BVALS = np.loadtxt("/home/mri/team/stages/sequence/bvals", dtype=int, ndmin=1)
FILE = "/home/mri/team/stages/postprocessing/dwi.nii.gz"
dwi = np.squeeze(nib.load(FILE).get_fdata())  # (x, y, b)

h.SNR=30
h.BOUNDS = [(10, 1000), (0.00001, 0.1)] 
h.BOUNDS_2C = [(0, 1), (10, 1000), (0.005, 0.5), (10, 1000), (0.00001, 0.005)]
# the parameters differ by orders of magnitude, so the optimiser works on scaled parameters
h.SCALE_2C = np.array([1, 100, 0.1, 100, 0.001])
h.OBJECTIVE = "rician"

objective = h.make_objective(h.OBJECTIVE, sigma=1 / h.SNR)

BVALS = np.array(
    [0, 1, 3, 9, 18, 32, 54, 88, 110, 147, 180, 200, 230, 270, 300, 350, 400, 450, 500],
    float,
)  # s/mm²
mask = dwi[..., 0] > 0  # the placenta section: everything else is zero
ii, jj = np.where(mask)



results = np.zeros([len(ii),5])
for n, (i, j) in enumerate(zip(ii,jj)):
    res1 = minimize(objective, x0=[500,0.003], args=(dwi[i,j,:], BVALS), method="L-BFGS-B", bounds=h.BOUNDS)
    res2 = h.fit_2c(dwi[i,j,:], BVALS, *res1.x)
    results[n] = res2.x

nii = nib.Nifti1Image(results, affine=None)

output = "/home/mri/team/stages/reconstruction/dwi.nii.gz"
nib.save(nii, output)