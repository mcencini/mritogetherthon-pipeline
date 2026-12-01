# Simulation (day 2)

Simulate the sequence on one of the placenta phantoms with KomaMRI.

| | |
|---|---|
| **Reads** | `sequence.seq`, `bvals`, `bvecs`, a phantom of the hands-on material's `data/phantoms` |
| **Writes** | `raw.mrd` |

- `raw.mrd`: ISMRMRD raw data. Each acquisition is one k-space line, numbered
  by its counters: `idx.repetition` is its volume, from 0, and
  `idx.kspace_encode_step_1` its line, from 0. Each volume holds each line
  once.

While the difference between a ROI with blood flow and one without is striking:

![Plot the decay with increasing b value](flowPhantomDecay.jpg)

Adding the rigid motion due to respiration doesn't change the results:

![An almost identical plot of the decay with increasing b value](fullPhantomDecay.jpg)

Some noticeable difference appears when a fetal kick happens during the acquisition of the slice

![The phantom is half obscured due to the motion](effect_ofKick.png)

We added some hardware delay to the acquisition to have more fun with the recosntruction.

![Nyquist ghosting induced by hardware delay](nyquist_ghosting.png)