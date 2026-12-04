import numpy as np
import nibabel as nib

FILE_DWI = "/home/mri/team/stages/postprocessing/dwi.nii.gz"
FILE_ADC = "/home/mri/team/stages/analysis/adc_full.nii.gz"
dwi = np.squeeze(nib.load(FILE_DWI).get_fdata()) 
targ = np.squeeze(nib.load(FILE_ADC).get_fdata())
mask = targ.squeeze().mean(-1) > 0
train = np.random.choice(np.arange(mask.sum()), size=(mask.sum()*4)//5, replace=False)
test = np.setdiff1d(np.arange(mask.sum()), train)
np.save("/home/mri/team/stages/analysis/full_signals.npy", dwi.squeeze()[mask, :][train, :])
np.save("/home/mri/team/stages/analysis/full_targets.npy", targ.squeeze()[mask, :][train, :])
np.save("/home/mri/team/stages/analysis/full_signals_test.npy", dwi.squeeze()[mask, :][test, :])
np.save("/home/mri/team/stages/analysis/full_targets_test.npy", targ.squeeze()[mask, :][test, :])