# How to run this pipeline

The simplest way is:
```bash
bash run_pipeline.sh
```
which runs the missing steps with the bvalues found in build_seq.py.

More options are available:
```bash
bash run_pipeline.sh [redoall [no_motion [many_b]]]
```

All are 0 or 1, default 0, you can specify only the first one, but if you want to pass the second or third you must specify the previous ones.

- **redoall** : forces recomputing steps which already have output
- **no_motion** : disables the motion during simulation
- **many_b** : assumes a dense sampling of b values and fits the maps directly, then trains TADRED models to find an optimal subset.

## Suggested workflow
```bash
bash run_pipeline.sh 1 1 1
# follow the instructions
bash run_pipeline.sh 1
```
this runs the pipeline once with many b values, pick a reasonable number (we think 15 might do), follow the instructions to set them up, run again (overwriting) with motion and using TADRED to estimate the maps.

## Missing bits

- Screenshots (sorry Anais)
- QC

We're aware, TADRED integration was missing at the deadline, niw it's clearly too late to implement QC. We'll kindly ask the baby to kick less, they are known for listening.
