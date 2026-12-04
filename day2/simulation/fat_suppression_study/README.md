# Fat-suppression method comparison

This study compares no preparation, CHESS, SPIR, SPAIR and STIR using the Day 1 Pulseq compiler, Day 2 KomaMRI raw simulation, and the earlier EPI reconstruction. It is an idealized research experiment, not a clinical comparison.

## Phantom and acquisitions

The original IVS and outer phantoms contain 65,295 spins, all with `Δw = 0`. A second phantom adds a synthetic layer extending up to 4 mm outside their projected boundary. The layer has 1,989 in-plane positions and 32 through-slice samples (63,648 spins), T1 = 350 ms, T2 = 80 ms, and Δw/(2π) = −220.33 Hz (−3.45 ppm at 1.5 T). It approximates a boundary fat layer, not an anatomical maternal-fat segmentation. Through-slice sampling models dephasing by the z spoiler. All motion is frozen; B0 and B1 are spatially uniform and no noise is added.

![Original phantom and synthetic fat layer](phantom_interface_geometry.png)

Each of the five methods was simulated twice, with the original phantom and with the added fat. The ten `.mrd` files are `raw_original_METHOD.mrd` and `raw_boundary_fat_METHOD.mrd`, where METHOD is `none`, `chess`, `spir`, `spair` or `stir`. All acquisitions are b=0, single slice, TE 47 ms, TR 8 s, and 1.5 T. SPIR, SPAIR and STIR use TI = 243 ms from inversion center to excitation center. TI was selected for this illustrative fat T1 and is not a universal choice.

## Reconstructed data

![POCS reconstruction of all methods](all_methods_reconstruction.png)

All panels share a grayscale window. The EPI chemical shift displaces the fat layer from its physical location, potentially into or across the placenta. Raw signals were placed on the Cartesian grid with the direct Kaiser–Bessel radial-basis interpolator, then reconstructed using 24 POCS iterations. All ten trajectory arrays and ky masks matched; measured complex k-space was restored in POCS.

![Isolated fat component](all_methods_fat_component.png)

To isolate the added fat, the original-phantom complex zero-filled image is subtracted from the boundary-fat complex zero-filled image for the same preparation. The ratios use the L2 norm of those **complex, zero-filled images**, before magnitude and before nonlinear POCS; they are not ROI means or SNR. The original-phantom ratio compares its complex image norm with the no-preparation image norm.

| Preparation | Isolated fat signal / no prep | Original phantom signal / no prep |
|---|---:|---:|
| None | 1.000 | 1.000 |
| CHESS | 0.064 | 0.999 |
| SPIR | 0.020 | 0.996 |
| SPAIR | 0.085 | 0.991 |
| STIR | 0.142 | 0.722 |

These are properties of this one pulse design, TI, phantom and noiseless single-slice simulation—not a ranking of methods. In particular, STIR also attenuates the original phantom's water-like signal.

## RF waveforms and expected response

![Exported RF waveform shapes and carrier offsets](fat_methods_rf_profiles.png)

The top row shows the real baseband RF waveform and magnitude envelope; the bottom row shows the carrier offset or the SPAIR frequency sweep. Fat (−220.33 Hz) and water (0 Hz) are marked by dotted lines. The STIR pulse is applied with a slice-select gradient, which is not shown in this RF-only plot.

- **CHESS:** 12 ms Gaussian 90° fat-selective saturation, then a spoiler.
- **SPIR:** 12 ms Gaussian 180° fat-selective inversion, spoiler, then recovery to TI.
- **SPAIR:** 30 ms adiabatic hyperbolic-secant fat-selective inversion with frequency sweep, spoiler, then recovery to TI.
- **STIR:** 6 ms slice-selective broadband sinc inversion of fat and water, spoiler, then recovery to TI. This implementation uses a twice-slice-thickness inversion slab.

![Pre-excitation frequency response](fat_methods_spectral_response.png)

These are KomaMRI simulations of longitudinal magnetization immediately before the imaging excitation, for spins at z=0 as their off-resonance is varied. The orange and blue curves use T1 values of 350 ms and 1510 ms respectively at **every** frequency; the dotted lines mark the nominal fat and water frequencies. STIR's response is shown at the slice center; its slice-select gradient and finite inversion bandwidth make the response position dependent. The curves do not model a multi-peak fat spectrum, spatial B0/B1 variation, or steady-state effects in a multislice acquisition.

The plotted STIR RF pulse peaks at approximately **15.6 µT**. The KomaMRI `Scanner()` used for the simulation lists B1 = 10 µT in its default `HardwareLimits`; the simulation and Pulseq timing checks do not establish that the pulse is feasible on a target scanner. RF peak, SAR, gradient/PNS limits, B0/B1 robustness and multislice interactions require separate scanner-specific validation before use.

## Reproduce

In the workshop container, set `STUDY` to this folder and choose a dedicated writable output directory. Scripts may replace their own named outputs. The first script uses the included pinned `study_config.json` and the current Day 1 compiler.

```bash
export STUDY=/path/to/fat_suppression_study
export FAT_COMPARE_DIR=/tmp/fat_methods_study
export PULSEQ_ROOT=/home/mri/team/day1/pulseq
export PHANTOM_DIR=/home/mri/material/data/phantoms

python "$STUDY/generate_sequences.py"
python "$STUDY/make_interface.py"
julia --startup-file=no "$STUDY/simulate_methods.jl"
python "$STUDY/reconstruct_methods.py"
julia --startup-file=no "$STUDY/spectral_response.jl"
python "$STUDY/plot_rf_and_spectra.py"
```

The package includes the exact tested sequences and manifests, ten raw files, complex reconstructed arrays (`reconstructed_images.npz`), the frequency sweep data (`spectral_response.tsv`) and numerical metrics (`comparison_metrics.json`). The ten full simulations take several minutes on one CPU thread.
