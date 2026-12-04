# Configure and compile diffusion EPI sequences

The Day 1 compiler generates independent Pulseq EPI sequences for b=0 and the requested diffusion directions. It also offers research implementations of CHESS, SPIR, SPAIR and STIR preparation. These are simplified prototypes, not validated copies of vendor sequences.

## Select a fat-suppression method

In `configs/placenta_dti.json`, set `fat_suppression.method` to one of:

| Method | Preparation | Important limitation |
|---|---|---|
| `none` | No fat preparation | Fat can produce an EPI chemical-shift artifact. |
| `chess` | Frequency-selective Gaussian 90° pulse and spoiler | Sensitive to B0 and B1 variation. |
| `spir` | Frequency-selective Gaussian inversion, spoiler, then recovery delay | Nonadiabatic; dependent on inversion angle and timing. |
| `spair` | Frequency-selective hyperbolic-secant adiabatic inversion, spoiler, then recovery delay | The pulse profile and adiabaticity must be verified over the actual B0/B1 range. |
| `stir` | Slice-selective, non-spectral inversion, spoiler, then recovery delay | Also inverts water and can lower water signal; slab overlap/cross-slice effects need validation. |

For example:

```json
"fat_suppression": {
  "method": "spair",
  "field_strength_t": 1.5,
  "inversion_time_ms": 243
}
```

The compiler supplies the other default settings when omitted. For compatibility, old configs with `enabled: true` and no `method` still select CHESS. If `method` is `none` while `enabled` is true, CHESS is also selected to preserve old scripts that toggle only the boolean. Set both `method: none` and `enabled: false` to switch suppression off explicitly.

For SPIR, SPAIR and STIR, `inversion_time_ms` is measured **from the inversion pulse center to the imaging excitation pulse center**. The default 243 ms is a demonstration value near `T1_fat * ln(2)` for the illustrative `T1_fat = 350 ms` phantom, not a universal or clinically optimized TI. Fat T1, preparation efficiency, timing and steady state all matter. The pulse duration and TI are included in the per-slice TR budget, and an error is raised when TI or TR is too short. TE remains the excitation-to-echo time.

The default SPAIR prototype uses a 30 ms hyperbolic-secant pulse (`spair_beta`, `spair_mu`, and `spair_adiabaticity` are configurable). Its frequency sweep can overlap the water resonance, particularly at 0.55 T; the compiler emits a warning when the estimated sweep approaches water. The default STIR inversion uses a slice-selective 6 ms sinc pulse, a slice factor of 2 and a time-bandwidth product of 8. The sinc bandwidth and slice slab must be wide enough to cover fat and water, while avoiding unwanted adjacent-slice inversion. The UI exposes these parameters. Spectral inversion is non-slice-selective and is repeated before every slice, so cross-slice and steady-state effects must also be evaluated in multislice acquisitions.

## Command line and notebook UI

From the `pulseq` folder in the workshop environment:

```bash
python tools/compile_sequence.py configs/placenta_dti.json
```

Add `--interactive` to edit common parameters in a terminal, including the fat preparation and TI. Alternatively, open `notebooks/solution.ipynb`, run its setup cell, and use the **Fat preparation** dropdown in the widget cell at the end. The widget can save the config and compile the sequences. `ipywidgets` is required.

The JSON describes geometry in mm, TE and fat pulse durations in ms, TR in seconds and b-values in s/mm². Set `"timing": {"te_ms": "min"}` (alongside the other timing fields) to calculate the shortest **common** TE that supports all b-values and directions: the compiler finds each encoding's minimum and uses the largest for the whole protocol. This preserves a common T2 weighting. The manifest records `common_te_ms` and each encoding's actual `te_ms`. Specify a positive number for a fixed TE; compilation fails if that TE is too short. The terminal and notebook interfaces also accept `min`. Diffusion vectors are logical x = readout, y = phase encode, z = slice; they are normalized by the compiler. Output paths are relative to the config's directory. Existing named outputs are protected unless `--overwrite` is supplied. Every encoding is checked in a temporary directory before the output files are moved.

## Output and interpretation

The compiler writes one independent `.seq` file per encoding, plus ordered `.bval`, `.bvec` and manifest files. The default six directions span a full six-parameter tensor design; a warning is printed if the selected directions do not. The sidecars describe the separate `.seq` files, not a single combined 4D acquisition. Logical vectors must be transformed to the target image/patient coordinate convention when needed. The b-values are nominal diffusion-pair values, not a full effective b-matrix including imaging and crusher cross terms.

For an idealized 1.5 T KomaMRI test with fat T1 = 350 ms and water T1 = 1.51 s, TI = 243 ms and one slice, the b=0 central-echo fat/water magnitude ratios relative to no preparation were approximately: CHESS 0.064/0.997, SPIR 0.020/0.993, SPAIR 0.085/0.986, STIR 0.142/0.628. These are simulation-specific demonstrations, not method rankings or clinical performance estimates.

**Research use:** Passing Pulseq timing checks does not validate the actual tissue suppression, scanner RF power/SAR, PNS, gradient heating, interpreter compatibility or safety. Fat/water spectral profiles, B0/B1 sensitivity, multislice interactions, steady state and realistic fat composition require independent validation for the intended scanner and protocol.

## Validation scripts

Run `python -m unittest discover -s tests -p 'test_*methods.py'` for timing, TI and compatibility checks. To reproduce the idealized KomaMRI spin comparison, run `python tests/generate_fat_validation.py` and then `julia --startup-file=no tests/validate_fat_methods.jl` in the workshop environment. `FAT_VALIDATION_DIR` can select another temporary output directory. This test uses one slice, uniform field, fixed T1 values and no motion.
