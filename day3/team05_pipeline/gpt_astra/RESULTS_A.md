# Day 3 · Method A · Classical placental DWI processing

**MP-PCA without explicit floor subtraction gave the lowest f error on all three synthetic sets.** At SNR 10, subtraction reduced whole-image NRMSE from 0.1158 to 0.0703, but increased median relative f error from 12.42% to 29.39%.

| Set | Variant | Kept / 102 | f error % | f bias % | NRMSE all / low-b | T2* / ADC error % | T2*t / Dt error % | Process / score min |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| snr20 | A_none | 102 | **6.89** | -0.42 | 0.0458 / 0.0269 | 2.65 / 5.36 | 3.07 / 5.31 | 2.7 / 4.3 |
| snr20 | A_rician | 102 | **13.00** | -12.91 | 0.0373 / 0.0266 | 2.66 / 7.17 | 5.02 / 14.62 | 3.1 / 6.8 |
| snr10 | A_none | 102 | **12.42** | -3.30 | 0.1158 / 0.0577 | 4.85 / 11.18 | 6.48 / 14.40 | 3.6 / 9.9 |
| snr10 | A_rician | 102 | **29.39** | -29.36 | 0.0703 / 0.0509 | 5.35 / 19.29 | 13.13 / 42.86 | 5.4 / 7.0 |
| motion_snr20 | A_none | 100 | **6.77** | -1.46 | 0.0811 / 0.0660 | 2.72 / 5.09 | 3.19 / 5.64 | 4.4 / 5.6 |
| motion_snr20 | A_rician | 99 | **12.43** | -12.41 | 0.0791 / 0.0683 | 2.59 / 6.60 | 4.34 / 14.41 | 3.6 / 5.7 |

The shared scorer computes median absolute relative parameter errors and signed median f bias. Its two-compartment fit uses the same seeded sample of 1,500 mask voxels. Image NRMSE includes rejected volumes. Low-b covers b ≤ 200 s/mm². Processing times include loading, MP-PCA, registration and writing. Both variants share one denoising run per set. Wall times reflect concurrent team jobs and a four-core cap introduced during scoring.

**What drove f.** On noise-only SNR 20, MP-PCA lowered f error from the raw baseline of 11.00% to 6.89% and low-b NRMSE from 0.1046 to 0.0269. Neither SNR 20 variant resampled or rejected a volume. Floor subtraction introduced negative f bias on every set. The scorer applies a Rician likelihood to both variants, so these results assess subtraction under that fitting choice.

**Motion check.** On the same 256 motion-set voxels, f error was 11.00% raw, 7.54% after MP-PCA alone and 7.75% after registration and rejection without subtraction. Median two-compartment RSS fell from 0.0420 to 0.0137 to 0.0056 over the same 36 b/TE conditions. Both variants resampled all 12 moved volumes and rejected zero clean volumes. A_none rejected two of three dropouts and A_rician rejected all three. On noise-only SNR 10, the respective variants also resampled three and four volumes.

**Hannover.** The single real-data run used A_rician with least-squares fitting after shortest-TE b=0 normalization and direction averaging. Whole-mask medians were **T2* 136.97 ms**, **ADC 0.004187 mm²/s** and **f 0.3856**. Median voxel RSS was **0.17584** for one compartment and **0.02397** for two. Processing took 3.9 minutes and fitting took 11.1 minutes.

**Implementation.** MP-PCA uses a 5×5×5 patch within the mask bounding box plus four voxels. A_rician applies √max(S² − 2σ², 0) with voxelwise MP-PCA σ. Both variants use two rigid registration passes against b/TE-matched two-pool predictions with a shared T2*. Shortest-TE b=0 anchors stay fixed. Residual and signal-drop flags govern rejection. Model fitting and registration use no truth files. Synthetic labels enter only the post-run check.
