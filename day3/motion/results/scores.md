# Motion correction scores

## Displacement error against the true motion (noise-free run)
```
run              RMS err before breathing vols    max kicked kept   resid  rejected (false)
nonoise_none             2.25mm         2.25mm   4.38      2.68mm  0.1780  [26, 46] ([])
nonoise_b0               2.25mm         0.15mm   0.73      1.48mm  0.0933  [26, 46] ([])
nonoise_model            2.25mm         0.19mm   0.73      1.51mm  0.0917  [26, 46] ([])
truly kicked volumes: [6, 16, 26, 36, 46]
```

## Images against the motion-free truth (day3/shared/score.py functions)
```
truth moved into the reference volume's frame: -4.39 mm along y
run                          vols   NRMSE  b<=200   SSIM         input, same vols  rejected
runs/nonoise_none              50  0.2114  0.2043  0.848    0.2114  0.2043  0.848  [26, 46]
runs/nonoise_b0                50  0.0532  0.0515  0.987    0.2114  0.2043  0.848  [26, 46]
runs/nonoise_model             50  0.0535  0.0519  0.987    0.2114  0.2043  0.848  [26, 46]
truth moved into the reference volume's frame: -4.39 mm along y
run                          vols   NRMSE  b<=200   SSIM         input, same vols  rejected
runs/snr20_s42_b0              50  0.0699  0.0678  0.974    0.2166  0.2095  0.837  [26, 46]
runs/snr20_s42_model           50  0.0710  0.0687  0.974    0.2166  0.2095  0.837  [26, 46]
truth moved into the reference volume's frame: -4.39 mm along y
run                          vols   NRMSE  b<=200   SSIM         input, same vols  rejected
runs/snr10_s42_b0              50  0.1003  0.0967  0.942    0.2313  0.2242  0.806  [26, 46]
runs/snr10_s42_model           50  0.0996  0.0960  0.943    0.2313  0.2242  0.806  [26, 46]
```

## Robustness to noise (4 noise seeds per SNR)

| SNR | Method | Seeds | Mean error (mm) | Worst volume (mm) | Ruined missed | False rejects |
|---|---|---|---|---|---|---|
| 20 | b0 | 4 | 0.26 | 1.02 | 0/8 | 0 |
| 20 | model | 4 | 0.30 | 1.01 | 0/8 | 0 |
| 10 | b0 | 4 | 0.42 | 1.49 | 0/8 | 0 |
| 10 | model | 4 | 0.48 | 1.35 | 0/8 | 0 |
