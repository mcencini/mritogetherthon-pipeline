# MRI TogetherThon 2026: the pipeline

The open-source, end-to-end pipeline for placenta diffusion MRI that the
[MRI TogetherThon](https://mritogether.esmrmb.org/26m/) builds, from the
sequence to the analysis. This repository holds the contract of each stage
and every team's pipeline, in the team's pull request. The hands-on
notebooks and data are in the
[environment's repository](https://github.com/mcencini/mritogetherthon).

Everything runs in the TogetherThon's environment: set it up first, as that
repository explains.

## Team 03 pipeline

Run this from the repository root inside the TogetherThon environment:

```bash
./run_pipeline.sh
```

The command creates a fresh directory under `outputs/`. It regenerates the Day 1 sequence, simulates and reconstructs the seven volumes, corrects motion and fits directional ADC. The default model includes continuous flow and breathing. Set `DATASET=all_motion` to add the three fetal kicks. Use `PHANTOM_DIR` to point to existing workshop phantom files if they are outside the standard material directory. Missing phantoms are fetched from the organisers' Zenodo record.

| Stage | Result in the run directory |
| --- | --- |
| Sequence | `day1/sequence.seq`, `day1/bvals`, `day1/bvecs` |
| Simulation | `day2/simulation/raw.mrd` |
| Reconstruction | `day2/reconstruction/flow_breathing/dwi.nii.gz` by default |
| Motion correction | `day3/dwi.nii.gz` and its matching b-table |
| Analysis | `day4/adc.nii.gz`, `day4/metrics.json` |

![Team 03 sequence, raw simulation, reconstructed and corrected DWI, and directional ADC](day4/results/pipeline-preview.png)

See [Day 1](day1/README.md), [Day 2](day2/README.md), [Day 3](day3/README.md) and [Day 4](day4/README.md) for the individual experiments and their limitations. The overview uses the centre slice of the simulated 2D phantom.

## Stages

Every team builds the same five stages, one a day on days 1 to 4, and joins
them end to end on day 5. Each stage reads files by name from the stages before
it and writes files by name for the stages after it: its contract, in its
folder's README.

| Stage | Day | Reads | Writes |
|---|---|---|---|
| [`sequence`](stages/sequence) | 1 | | `sequence.seq`, `bvals`, `bvecs` |
| [`simulation`](stages/simulation) | 2 | `sequence.seq`, `bvals`, `bvecs`, a phantom | `raw.mrd` |
| [`reconstruction`](stages/reconstruction) | 2 | `raw.mrd`, `sequence.seq`, `bvals`, `bvecs` | `dwi.nii.gz` |
| [`postprocessing`](stages/postprocessing) | 3 | `dwi.nii.gz`, `bvals`, `bvecs` | `dwi.nii.gz` |
| [`analysis`](stages/analysis) | 4 | `dwi.nii.gz`, `bvals`, `bvecs` | `adc.nii.gz`, `metrics.json` |

The contracts are a draft until the speakers confirm them.

## Teams

Each team works in its own fork of this repository, in a folder for each day,
`day1` to `day4`, at its root, and sends its work as a pull request from the
fork's `main` to its own branch here, `team-NN`. The teams' pull requests never
meet. [Working as a team](https://github.com/mcencini/mritogetherthon/blob/main/docs/teams.md)
explains how a team sets it up.

Every team's work is public, in its pull request: a team that did not build a
stage takes another team's. In the environment, `team use 12 day2/simulation`
copies that folder of team 12's pull request to `~/team`, with a `SOURCE.md`
naming its authors.

## Final submission

By the end of day 5, each team's pull request to its branch, `team-NN`, is its
final pipeline. At its root:

- **`run_pipeline.sh`** runs the whole pipeline, from the sequence to the
  analysis, in the environment, without anyone stepping in. It may read the
  organisers' material from `~/material`, and downloads anything else from a
  public, permanent address.
- **`README.md`** shows a screenshot of the result of each step, for the
  organisers and the tutors to assess.

The pull request's description has a checklist: tick each stage your team
developed itself. A stage not ticked comes from another team, or from the
organisers' material; the README says which.

## Evaluation

The organisers and the tutors assess each pipeline from its README and its
code. Runtime and peak memory, measured by running `run_pipeline.sh`, break
ties. Every team may submit; only teams that developed all five stages
themselves qualify for the prizes.

## For organisers

Create the teams' branches once the teams are numbered, from the state of
`main` the TogetherThon starts from:

```bash
for n in $(seq -w 1 50); do git push origin main:refs/heads/team-$n; done
```

Teams are not given write access to this repository: they send pull requests
from their forks.

To measure a team's pipeline: *Actions → Profile → Run workflow*, with the
number of its pull request. It runs `run_pipeline.sh` in the environment, on the
same kind of GitHub runner for every team, and reports its exit status, wall
time and peak memory in the run's summary.
