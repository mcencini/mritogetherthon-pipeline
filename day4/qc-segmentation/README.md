## Quality control and automatic segmentation

A hands-on exercise on the anonymised placenta ZEBRA scan of day 3, as the
pipeline delivers it: already preprocessed. The notebook damages a copy of it
(signal dropout, motion during an interleaved volume, a noisy volume) and checks
it with the speakers' tools: DTIPlayground's slice, interlace and tensor-fit QC,
MRIQC's image-quality metrics, and QSIRecon's tensor reconstruction, whose mean
diffusivity drives a fully automatic placenta segmentation. The segmentation is
then checked against the experts' mask and, as on a new scan, without it;
QSIRecon's mean-signal kurtosis is tried as a second diffusion map. The results
are written in the pipeline's format.

### In the environment

Everything it needs is in the environment: there is nothing to install.

1. **The data** is day 3's download, unpacked in `~/data/zebra-placenta`. (Elsewhere,
   set `ROOT` in the notebook's first code cell.)
2. **The notebook.** Open `qc_segmentation.ipynb` in your team's copy,
   `~/team/day4/qc-segmentation`, in the *Python 3* kernel, and work through it
   from the top: later cells use the code you write in earlier ones. `qc_helpers.py`
   must stay next to it.

The tools run from the notebook, for a few minutes each: DTIPlayground twice
(about 4 and 2 minutes), MRIQC once, in the background (about 6 minutes), and
QSIRecon's kurtosis model once (about 2 minutes).
Everything they and the notebook write goes to `~/data/zebra-placenta/day4_output`,
outside `~/team`; the results are `placenta_mask.nii.gz` and `metrics.json`.
