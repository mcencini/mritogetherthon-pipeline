# Day 3 slide figures

1. `01_snr20_scoreboard.png` — At SNR 20 all four methods lowered low-b NRMSE, but only MP-PCA alone lowered median relative f error below the 11.0% raw baseline, reaching 6.9%.
2. `02_floor_subtraction_bias.png` — With the scorer’s Rician likelihood, adding floor subtraction shifted median f bias from −0.4% to −12.9% at SNR 20 and from −3.3% to −29.4% at SNR 10.
3. `03_synthetic_high_b.png` — Clean, noisy and MP-PCA images of synthetic slice 11 share one grayscale window. MP-PCA reduces visible grain at b = 1000 s/mm² and TE = 205.02 ms.
4. `04_synthetic_f_maps.png` — Against known f on slice 11, MP-PCA reduced median absolute error from 0.0273 to 0.0177 in fraction units across 833 placental voxels.
5. `05_motion_check.png` — In the paired motion check, adding registration and rejection to MP-PCA lowered median RSS from 0.0137 to 0.0056 while median relative f error rose from 7.54% to 7.75%.
