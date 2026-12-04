from edmri.paths import CONFIG_PATH, RESULTS_PATH
import subprocess
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib

BVALS = np.loadtxt("/home/mri/team/stages/sequence/bvals", dtype=int, ndmin=1)  # s/mm²
out = Path(RESULTS_PATH, f"optimisation/examples/ADW{len(BVALS)}/tadred_results")
b_sel = np.loadtxt(out / "optimised_protocol.txt")
print("selected b-values:", b_sel)

FILE_DWI = "/home/mri/team/stages/postprocessing/dwi.nii.gz"
dwi = np.squeeze(nib.load(FILE_DWI).get_fdata()) 
mask = dwi[..., 0] > 200 
ii, jj = np.where(mask)


subprocess.run(
    [
        "edmri-apply",
        "--force",
        "--example",
        f"ADW{len(BVALS)}",
        "--config",
        "/home/mri/team/stages/analysis/apply_default.yaml",
        "data.input=/home/mri/team/stages/analysis/full_signals_test.npy",
        f"task_network={out}/trained_task_network.pt",
    ],
    check=True,
)
D_net = np.load(Path(RESULTS_PATH, f"application/examples/ADW{len(BVALS)}/predictions.npy"))

mp = np.zeros([dwi.shape[0], dwi.shape[1], 1, 5])
mp[ii, jj, 0, :] = D_net

nii = nib.Nifti1Image(mp, affine=None)

output = "/home/mri/team/stages/analysis/adc_optimal.nii.gz"
nib.save(nii, output)
