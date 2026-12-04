# Day 4 · Analysis stage (`analyze.py`, Sabian)

The last stage of the pipeline ([`stages/analysis`](../../stages/analysis)): it reads `dwi.nii.gz`, `bvals` and `bvecs`
and writes `adc.nii.gz` + `metrics.json`. It also writes `d.nii.gz` and `f.nii.gz`, the segmented IVIM maps.

```bash
# in the container, from ~/team
OMP_NUM_THREADS=1 python3 day4/analysis/analyze.py --in day3/motion/output --out ~/data/team05_analysis
# optional: score the ADC against the motion-free truth (moved into the output's frame, see day3/motion/README.md)
#   --truth DIR_WITH_truth_dwi.nii.gz_AND_bvals  --truth-shift-mm -4.39
# optional: --mask placenta_mask.nii.gz (e.g. from qc_and_segment), --bmax 1000, --bmin-d 200, --no-floor-correction
# phantom runs: score each region against its own target (run_pipeline.sh does this)
python3 day4/analysis/phantom_labels.py --like RUN/recon/dwi.nii.gz --out RUN/labels.nii.gz   # ~8 s
#   then add --labels RUN/labels.nii.gz
```

## What it does, and why

| Step | Choice | Source |
|---|---|---|
| Noise | σ = median / √(2 ln 2) (Rayleigh median) of the background, outside the mask dilated by 6 voxels | Q10 A1 |
| Noise floor | every volume: √max(M² − 2σ², 0) | Day 3 recipe |
| Directions | arithmetic mean of the volumes of each b-value | Q2 (geometric means bias IVIM) |
| `adc.nii.gz` | weighted (S²) log-linear mono-exponential fit, b ≤ 1000, mm²/s, NaN outside the mask | Q9 lookup B09 |
| `d.nii.gz` | the same fit on b ≥ 200 | Q1, Q9 lookup B08 |
| `f.nii.gz` | segmented: f = 1 − S0(D fit) / S0(measured) | Q9 lookup B01–B03 |
| D\* | not fitted: test-retest error > 50% with almost every method | Q9 lookup B01 |
| Mask | `--mask`, or mean b0 > 10% of its maximum (the day3/shared rule), largest component | |

Literature: `Literature/Results/Q9/Q9_quick_lookup.md` and `Q10/Q10_SLR.md` (outside the repository).

## `metrics.json`

Fit setup (`b_values`, `adc_b_range`, `d_b_range`, `floor_correction`, `mask_source`, `mask_voxels`), noise
(`sigma_background`, `snr_b0`), the maps (`adc_/d_/f_` median, IQR, mean), fit quality (`adc_fit_r2_*`,
`adc_fit_fraction`, `adc_negative_fraction`, `f_out_of_0_1_fraction`), plausibility (`adc_in_tissue_range_fraction`
for 1.0–3.5 ×10⁻³ mm²/s, the placenta/fluid window) and `runtime_s`. With `--truth`, also `adc_bias_pct` (median
relative error), `adc_nrmse`, `adc_truth_slope` and `adc_truth_r2` (QIBA-style).

With `--labels` (from `phantom_labels.py`: 1 static, 2 blood, 3 mixed), per region: `<region>_voxels`, `_adc_median/iqr/mean`,
`_adc_negative_fraction`; for blood and mixed also `_d_median`, `_f_median`. Static tissue is scored against its truth,
ADC = 0: `static_adc_within_tolerance_fraction` (|ADC| < 10⁻⁴ mm²/s) and `static_adc_ok` (|median| < 10⁻⁴).
Static tissue should also not change with b at all: `static_signal_ratio_by_b` is the median S(b)/S(0) per b (target
1.00, on the floor-corrected shell averages the fit uses) and `static_signal_ratio_max_deviation` its worst |ratio − 1|.
A jump at every b > 0 goes into the fit intercept, so the ADC check cannot see it; this one does.

## Checks (3 Dec)

**Synthetic data** (D = 1.7 ×10⁻³, f = 0.30, D\* = 0.05, 3 directions, Rician noise):

| SNR | σ est (true) | D est | f est |
|---|---|---|---|
| 1000 | 0.10 (0.10) | 1.70 ×10⁻³ | 0.300 |
| 50 | 2.01 (2.00) | 1.70 ×10⁻³ | 0.300 |
| 20 | 5.00 (5.00) | 1.70 ×10⁻³ | 0.300 |

ADC comes out at 2.2 ×10⁻³, above D, as it should: it includes the perfusion signal.

**Day 3 pipeline output** (`day3/motion/output`, 50 volumes, 693 mask voxels): runtime 0.2 s, SNR_b0 89.
Against the motion-free truth (shifted −4.39 mm): ADC bias −1.4%, NRMSE 0.116, slope 0.93, R² 0.975 over 413 voxels.

**Why the median for σ.** On the Hannover scan, ⟨M²⟩/2 of the background gave σ = 26 at TE 117 but 14 at TE 161:
ghosts of the body leak into the background, more at short TE where the signal is higher. The Rayleigh median,
further from the body, gives σ ≈ 12 at every b and every TE, as noise should.

## Hannover scan (one TE at a time)

```bash
python3 day4/analysis/hannover_input.py          # writes ~/data/zebra-placenta/team05_analysis/te*/in
for d in ~/data/zebra-placenta/team05_analysis/te*; do python3 day4/analysis/analyze.py --in $d/in --out $d/res; done
```

`hannover_input.py` splits the scan by TE and leaves out the dropouts that are real in the original scan
(volumes 4, 7, 10, 52, 55, from the QC track). It never reads the experts' mask for analysis.

Whole-body results (automatic mask, **not** the placenta: there is no reliable automatic placenta mask yet):

| TE (ms) | volumes | σ | SNR_b0 | ADC median (×10⁻³) | D median (×10⁻³) | f median | R² median |
|---|---|---|---|---|---|---|---|
| 117 | 33 | 11.9 | 33 | 3.35 | 1.63 | 0.51 | 0.77 |
| 161 | 32 | 11.9 | 31 | 3.47 | 1.68 | 0.53 | 0.77 |
| 205 | 32 | 11.9 | 27 | 3.44 | 1.64 | 0.54 | 0.76 |

SNR falls with TE as it should. The ADC near 3.4 ×10⁻³ is the amniotic fluid's (≈ 3.0 ×10⁻³ at 37 °C, Q10 A2),
which fills much of the mask. f rises with TE: blood has a longer T2 than tissue, so the perfusing fraction looks
larger at long TE (Q10 A3). Placental numbers need a placenta mask: pass one with `--mask` when it is reliable.

## Limits

- **The Day 2 phantom has no molecular diffusion**, only in-plane flow, so its ADC is near 0 (median 4.6 ×10⁻⁵),
  34% of voxels are negative, and the mono-exponential R² is low (median 0.26). That is the phantom, not the fit;
  the plausibility metrics are meant for real placenta data. On the phantom, use `--labels`: on the 4 Dec clean run,
  static tissue gives a median ADC of −0.9 ×10⁻⁵ (70 % within ±10⁻⁴ of the truth, 0), `static_adc_ok` true.
  But static S(b)/S(0) is 1.03–1.06 at every b > 0 (max deviation 0.058), not 1.00: the b > 0 images are brighter
  than b0 (review problems 1 and 2).
- **`blood_f_median` is near 0 (−0.025), not a blood fraction.** The blood label is every voxel the flow ever
  touches over the 501 time points, and about ¾ of them barely decay (median S(1000)/S(0) ≈ 1.0); only the quarter
  with S(1000)/S(0) < 0.61 shows IVIM-like decay (f median +0.39). The b > 0 jump above then pushes the
  barely-decaying voxels below 0: dividing it out moves the median to +0.016. Read `blood_*` as "the flow region",
  not as pure blood.
- **One echo time assumed.** For multi-echo ZEBRA data, select one TE first (`hannover_input.py` does); averaging
  across TE mixes T2 into the ADC.
- σ from the Rayleigh median is exact for one-coil noise only; real multi-coil noise is non-central χ (Day 3), so
  σ and the floor correction are approximate. The scan's integer values also quantise the median (σ = 14 / 1.18).

## `qc_and_segment.py` (notebook §8.5)

Volume QC + placenta segmentation + segmentation QC in one call, with no experts' mask, no prints and no plots:

```
python day4/analysis/qc_and_segment.py BIDS_DIR OUT_DIR [--protocol team05_protocol.yml]
```

```python
from qc_and_segment import qc_and_segment
flagged, mask, metrics = qc_and_segment(bids_dir, out_dir, protocol=None, segment_fn=None)
```

- Input: the notebook's BIDS folder (`write_bids`: one series per TE). Output in `OUT_DIR`: `placenta_mask.nii.gz`,
  `metrics.json`, `flagged.json` (reason per volume), `work/` (DTIPlayground and QSIRecon outputs). About 3 min.
- §2 QC: DTIPlayground SLICE + INTERLACE with `team05_protocol.yml` (rotation 1.5°, translation 4 mm), plus the
  background-noise check (σ > 1.5× the scan median). Flagged volumes are named `<series>#<index>`, e.g. `TE117#2`.
- §5: features (b = 0 at the shortest TE, T2 ratio, QSIRecon MD on the kept volumes), then `segment_fn(features, body)`.
  Pass your own `segment_fn` to swap the segmentation without touching the rest.
- §6.2: the same segmentation with no QC and with every threshold ±10 %. `segmentation_ok` = 1 connected piece,
  150–1200 ml, and every stability Dice ≥ 0.8.

`check_qc_and_segment.py` scores the result on the damaged day-4 scan (it is the only place the experts' mask is read).

| Damaged day-4 scan | Result |
|---|---|
| Flagged volumes (notebook numbering) | 4, 7, 10, 20, 52, 55, 58, 93, 95 (same as `day4/qc/`) |
| Mask vs experts' mask (default `segment()`) | 1064 ml vs 625 ml, Dice 0.51, mean surface distance 13 mm, HD95 54 mm |
| Stability Dice: no QC / thresholds −10 % / +10 % | 0.91 / 0.73 / 0.82 |
| `segmentation_ok` | False: the mask grows into neighbouring soft tissue, and the −10 % check catches it without the reference |

The default thresholds are a baseline. The T2 ratio separates fluid (≈ 0.9) and muscle (≈ 0.2) from the placenta, but
the placenta's band (0.45–0.75) overlaps other soft tissue, and MD in the body is one broad peak.
