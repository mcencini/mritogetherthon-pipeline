# Day 3: placenta MRI processing and results

This team copy includes the scripts, notebooks with their existing execution outputs, the small Nottingham input and the completed fitting, denoising, and motion-correction results. Teaching material is adapted from the organisers' [Day 3 hands-on](https://github.com/mcencini/mritogetherthon/tree/main/handson/day3).

## Notebooks and inputs

| Notebook | Input | Status |
| --- | --- | --- |
| [Hannover ZEBRA fitting](process-055T/process_data_scan.ipynb) | Hannover data downloaded separately | T2*-ADC, T2*-IVIM, and MSE versus Rician comparison |
| [Nottingham denoising and IVIM](ivim-denoise-fit/ivim_denoise_fit_completed.ipynb) | Bundled Nottingham DWI slice | Denoising, segmented IVIM fits, and parameter maps |
| [Phantom and selective DWI motion correction](moco-phantom/moco_phantom_completed.ipynb) | Downloaded phantom for Sections 0–5 and [Day 2 reconstructions](../day2/reconstruction/outputs) for Section 6 | Rigid and nonrigid phantom experiments, then selective local correction of the reconstructed DWI |

Open each notebook in its own directory with the Python 3 kernel. No Git LFS download is required for this Day 3 folder. The Hannover archive and large motion phantoms are intentionally kept outside the repository. File sizes and SHA-256 hashes for the files supplied here are recorded in `data_manifest.json`.

For the completed ZEBRA notebook, unpack the organisers' `zebra-placenta.zip` in `~/data/day3/Hannover`, keeping the `scan` series folders, `grad_echo_scan.txt` and mask together. The notebook searches recursively. Change `ROOT` if the input is elsewhere. Results are written to `day3/results/Hannover` and are already supplied for inspection without rerunning the fits.

The Nottingham setup first uses the bundled sibling `../Nottingham` directory, with `~/data/day3/Nottingham` as a fallback. `Nottingham/readme.txt` documents the 19 b-values in the single slice.

The motion exercise creates 2D frames of the same phantom at different times, with breathing and local kicks. It studies rigid and non-rigid frame-to-reference registration; it does not reconstruct a 3D volume from slices. Its helper first looks for the phantom files in the original environment locations, then uses its original Zenodo download fallback.

## Completed ZEBRA experiment

The data contain 12 b-values at three echo times (102 volumes). Direction averaging yields 36 (b, TE) combinations. The notebook fits a one-compartment T2*-ADC model in 9,771 placenta voxels using grid search and bounded L-BFGS-B, then fits a five-parameter T2*-IVIM model to the mean signal and 833 voxels on slice 11 (zero-based).

For the mean signal, RSS is 0.16447 with one compartment and 0.0080762 with two compartments. The exercise's RSS-based BIC is -186.82 and -284.57 respectively. This BIC uses a Gaussian residual criterion, rather than the Rician likelihood BIC.

![Mean signal model comparison](results/Hannover/t2ivim_slice_11/mean_model_comparison.png)

![Two-compartment slice parameter maps](results/Hannover/t2ivim_slice_11/slice_parameter_maps.png)

Section 7.1 compares MSE and Rician estimates on the same 9,771 voxels. Their median T2* estimates are 137.68 and 138.78 ms; median ADC estimates are 0.004139 and 0.004402 mm²/s. The ADC absolute difference correlates with the fraction of low signals (Spearman rho 0.625). The low-signal fraction uses the assumed `SNR=20` and is only a proxy. There is no parameter ground truth for these real data.

![MSE and Rician slice differences](results/Hannover/objective_comparison/mse_vs_rician_slice_differences.png)

[View all paired scatter plots](results/Hannover/objective_comparison/mse_vs_rician_scatter.png).

## Motion correction and denoising

[Section 6 of the completed motion notebook](moco-phantom/moco_phantom_completed.ipynb#6.-Apply-selective-motion-correction-to-the-Day-2-DWI) fits each same-b prediction with the target volume held out. Two disjoint diffusion subsets cross-check local displacement before a warp is applied. The `all_motion` run selected volume 3 (b=500), lowering its nRMSE from 0.1485 after rigid correction to 0.0697. The breathing-only run retained the rigid results. `flow_only` was used only after the corrected outputs and decisions were saved.

- [Selective DWI motion correction](results/day2_dwi_selective_moco) includes corrected NIfTI files, b-tables, volume decisions, and simulation scores.
- [Motion comparison notebooks](day2-motion-correction) document the translation baseline, iterative signal-model experiment, reference ablation, and historical reference-assisted comparison. Their result folders distinguish each experiment.
- [Phantom motion results](results/motion_correction) include corrected time series, estimated fields, metrics, and figures.
- [Nottingham results](results/Nottingham) include denoised DWI series, raw and denoised IVIM parameter maps, and fit diagnostics.

## Hannover result files

- `results/Hannover/scan_t2s_map.nii.gz` and `scan_adc_map.nii.gz`: original whole-placenta one-compartment estimates.
- `results/Hannover/t2ivim_slice_11/`: five two-compartment parameter maps, the fitted-slice mask, numerical fits, mean-fit summary, validation report and figures. Maps contain fitted values on slice 11 only; other voxels are NaN.
- `results/Hannover/objective_comparison/`: MSE and Rician T2*/ADC maps, paired estimates and voxel coordinates, figures and numeric summary.

The comparison reuses the completed section 4 fit for its current objective. Rerun section 4 whenever the data, protocol, objective or fitting settings change. The original `process-055T/process_data.ipynb` is retained as a teaching template with its original input conventions and remaining TODOs. The optional ZEBRA Section 5 bound-counting exercise remains in the teaching material. Local backups and Jupyter checkpoints are not part of the experiment results.
