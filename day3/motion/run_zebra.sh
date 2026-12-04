#!/bin/sh
# Score classical motion correction on Sabian's motion_snr20 set (Hannover-based, known truth).
# Needs the shared sets: cd ../team05_pipeline && python t5_shared.py make
# Outputs stay in ~/data/zebra-placenta/team05_output/josh_motion (Data Use: never in ~/team).
# Each score appends a row to ~/data/zebra-placenta/team05_output/shared/scores.csv.
# About 35 min on CPU (MP-PCA alone is about 14 min).
set -e
cd "$(dirname "$0")"
S=$HOME/data/zebra-placenta/team05_output
SH=$S/shared
O=$S/josh_motion
MASK=$HOME/data/zebra-placenta/scan/scan_zebra_mask_placenta.nii.gz
SCORE="python3 ../team05_pipeline/t5_shared.py score"

# 1. this method on the noisy data
python3 zebra_motion.py $SH/motion_snr20.nii.gz --grad $SH/grad.txt --mask $MASK --out $O/reg --jobs 8

# 2. the team's MP-PCA, once; then both motion methods on its output
(cd ../team05_pipeline && python3 - <<'EOF'
import os, numpy as np, nibabel as nib
import t5_core as c, t5_denoise as d
S = os.path.expanduser("~/data/zebra-placenta/team05_output")
img = nib.load(f"{S}/shared/motion_snr20.nii.gz")
_, grad, mask, _, _ = c.load()
os.makedirs(f"{S}/josh_motion/mppca", exist_ok=True)
nib.save(nib.Nifti1Image(d.mppca(img.get_fdata(dtype=np.float32), mask), img.affine),
         f"{S}/josh_motion/mppca/dwi.nii.gz")
print("MP-PCA done", flush=True)
EOF
)
python3 zebra_motion.py $O/mppca/dwi.nii.gz --grad $SH/grad.txt --mask $MASK --out $O/mppca_reg --jobs 8
(cd ../team05_pipeline && python3 - <<'EOF'
import os, numpy as np, nibabel as nib
import t5_core as c, t5_motion as m
S = os.path.expanduser("~/data/zebra-placenta/team05_output")
img = nib.load(f"{S}/josh_motion/mppca/dwi.nii.gz")
_, grad, mask, _, _ = c.load()
cor, keep, log = m.correct(img.get_fdata(dtype=np.float32), grad, mask)
os.makedirs(f"{S}/josh_motion/mppca_sabian_mc", exist_ok=True)
nib.save(nib.Nifti1Image(cor, img.affine), f"{S}/josh_motion/mppca_sabian_mc/dwi.nii.gz")
np.savetxt(f"{S}/josh_motion/mppca_sabian_mc/keep.txt", keep.astype(int), fmt="%d")
EOF
)

# 3. score
$SCORE $O/reg/dwi.nii.gz --set motion_snr20 --keep $O/reg/keep.txt --label josh_reg_reject_v2
$SCORE $O/mppca/dwi.nii.gz --set motion_snr20 --label mppca_only
$SCORE $O/mppca_reg/dwi.nii.gz --set motion_snr20 --keep $O/mppca_reg/keep.txt --label mppca_josh_reg_reject
$SCORE $O/mppca_sabian_mc/dwi.nii.gz --set motion_snr20 --keep $O/mppca_sabian_mc/keep.txt --label mppca_sabian_mc
