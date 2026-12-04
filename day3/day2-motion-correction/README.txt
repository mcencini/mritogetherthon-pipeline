Day 2 motion correction — corrected main workflow (no control used for correction)

Open in Jupyter: day3/day2-motion-correction/day2_dwi_motion_correction_independent.ipynb
Docker outputs: /home/mri/team/day3/results/day2_dwi_motion_correction_independent

Each case uses only its own first b0, data, mask and geometry to estimate 2D translations.
No flow_only image, b0, mask, motion field or per-volume target is available to correct_case.
No non-rigid correction or rotation is estimated. Local kicks may remain.
Original data and non-central planes are preserved; output pose is the moving first-b0 pose.

Run one case without any control directory:
python correct_day2_dwi_independent.py --input-dir CASE_DIR --output-dir OUTPUT_DIR
CASE_DIR requires dwi.nii.gz, bvals, bvecs. Dependencies: numpy scipy nibabel scikit-image SimpleITK matplotlib.
The notebook additionally requires ipykernel/nbclient to execute, and uses /home/mri/team unless TEAM_DIR is set.

Evaluation is a separate function after both outputs are frozen:
flow_only is a no-bulk-motion simulation control, used ONLY at this stage.
Pose-matched scores use a single translation of the control to the moving first-b0 pose, estimated from b0 only.
This scoring alignment is shared by all b-values; corrected outputs are not changed.
Native-coordinate scores are also saved and include the arbitrary reference-pose offset.
No parameters or model choices were tuned against control error.

Mean pose-matched control nRMSE (before -> after):
flow_breathing: 0.195555 -> 0.033535
  Native coordinate nRMSE (includes changed pose): 0.238537 -> 0.359559
all_motion: 0.184590 -> 0.055424
  Native coordinate nRMSE (includes changed pose): 0.260824 -> 0.362704

Why native-coordinate error can rise: the first moving b0 is not at the control pose.
The algorithm aligns volumes to this moving anchor, not to an unavailable absolute no-motion position.
This is why both native and pose-matched scores are reported.

Files: results/corrected/{case}/dwi.nii.gz, bvals, bvecs, registration_mask.nii.gz, motion_correction.json.
results/evaluation/{case}/evaluation.json records per-volume and mean scores, ADC proxy comparisons and pose alignment.
results/validation.json records synthetic shift/contrast checks and isolated real-case execution without control.
No changes to correction output hashes occurred during evaluation.
ADC values are apparent log-linear proxies, not physical ground truth.

Legacy paired-reference and control-b0 experiments have been labelled as reference-assisted only.
They are not the corrected main workflow. Their old outputs remain for traceability.
This addition has not been pushed to GitHub.

The completed motion notebook in ../moco-phantom includes the selective same-b workflow in Section 6. Its correction and evaluation helpers are selective_day2_moco.py and score_selective_day2.py. See ../results/day2_dwi_selective_moco for both datasets and all volume decisions.
