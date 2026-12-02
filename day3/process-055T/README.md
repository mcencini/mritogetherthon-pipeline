## Placenta T2*–diffusion fitting at 0.55 T

A hands-on exercise: fit a joint T2*–ADC model, then a two-compartment
T2*–IVIM model, voxel by voxel, to an anonymised placenta ZEBRA scan at
0.55 T. The notebook leaves the key pieces of the pipeline as
`TODO`s for you to write.

### In the environment

Everything it needs is in the environment: there is nothing to install.

1. **The data.** The scans, protocol file and placenta mask are downloaded
   separately. Unpack them in `~/data/zebra-placenta`, outside `~/team`:
   your team's folder is committed and sent with your work, and the data must
   not be. (Elsewhere, set `ROOT` in the notebook's first cell.)
2. **The notebook.** Open `process_data.ipynb` in your team's copy,
   `~/team/day3/process-055T`, in the *Python 3* kernel, and work through it
   from the top: later cells use the code you write in earlier ones.

It will:

- combine the twelve b-value series into one image with its protocol
- normalise, direction-average, and fit the T2*–ADC model in every placenta
  voxel, writing the maps to `ROOT/combined_output`
- fit the two-compartment model to the mean placenta signal and to one slice

Each fit takes a couple of minutes.

### Changes from the original

- `ROOT` points to `~/data/zebra-placenta`; the series folders, protocol file
  and mask are found anywhere under it, by pattern, and an empty folder is reported as such. `HELPERS_DIR` is
  unset: `helpers.py` is next to the notebook.
- `helpers.py`: the Rician objective computes log I0(z) as log I0e(z) + z, the
  same value, as I0 overflows for z above about 710 (bright voxels at SNR 20).
- The notebook's outputs are cleared, and `requirements.txt` is left out: the
  environment has its packages.
