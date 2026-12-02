## Placenta T2*–diffusion fitting at 0.55 T

Open **`process_data_scan.ipynb`** for the team's completed Hannover ZEBRA analysis, with the existing execution outputs and figures retained. Keep `helpers.py` beside it. It uses the anonymised `scan` prefix and loads the separately downloaded data from `~/data/day3/Hannover`.

Unpack the organisers' Hannover archive there, preserving the series folders, protocol file and mask. Change `ROOT` if needed. The input archive and scans are not committed. Results are included in `../results/Hannover`, which is also the adapted notebook's `OUTPUT_DIR`. See [the Day 3 overview](../README.md) for figures and result-file descriptions.

Completed work includes volume lookup, manual normalisation and checks against the helper, joint T2*-ADC grid-search/L-BFGS-B fitting, the T2*-IVIM signal model, RSS/BIC comparison, single-slice two-compartment fitting and the section 7.1 MSE/Rician comparison. The optional section 5 bound-counting exercise remains a TODO.

`process_data.ipynb` is the original organisers' exercise template, using the original `fm0080` prefix and `~/data/mibirth-zebra-scans` convention, with remaining TODOs. Use the adapted `process_data_scan.ipynb` for the provided Hannover download.

The helpers retain the organisers' normalisation and direction-averaging routines. Their Rician objective uses the scaled Bessel function to avoid overflow. The teaching material comes from the organisers' [Day 3 hands-on](https://github.com/mcencini/mritogetherthon/tree/main/handson/day3).
