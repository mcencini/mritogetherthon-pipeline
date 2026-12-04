# Sequence (day 1)

Design a diffusion-weighted EPI sequence for the placenta in Pulseq. The
b-values and diffusion directions are the team's choice.

| | |
|---|---|
| **Reads** | nothing: the day's notebook starts from a bare-bones diffusion EPI with ramp sampling |
| **Writes** | `sequence.seq`, `bvals`, `bvecs` |

- `sequence.seq`: a Pulseq file. Its ADC events split into as many equal
  volumes as there are b-values, acquired one volume after the other.
- `bvals`: FSL's format, one line with the b-value of each volume, in s/mm².
- `bvecs`: FSL's format, three lines with the unit direction of each volume
  (zero for b = 0).

No acceleration. Partial Fourier, if used, is reconstructed by zero filling.


Key features:
- The b values where optimised with TADRED which selected mostly large values for the IVIM model. However, 5 b values proved enough to achieve the same RMSE as using 18 values between 0 and 2500. We added b = 0 for reference.

- We kept a long TR (4 s ~ 3 x T1) to allow spin relaxation and limit saturation effects.

- We measure the diffusion along three axes (supposing anisotropy plays a role in placenta) not aligned with the xyz direction to allow for larger gradients and shorter TE (~4 ms / 7% shorter).

- We acquire the whole sequence twice to increase SNR.

Here a sample plot of the sequence for an individual off-centre slice with b > 0.

![Plots of the RF frequency and phase and of the ADC activity](seq_rfadc_plot.jpg)

![Plots of the gradient amplitudes](seq_grad_plot.jpg)

### Edit

- Removed unnecessary slices from the sequence
- Diffusion only in-plane (direction 'b')
- No repetition
- Adjusted b values