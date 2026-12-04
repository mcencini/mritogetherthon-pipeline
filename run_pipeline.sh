#!/bin/sh
# Team 05: the whole pipeline, unattended (DRAFT skeleton, Day 4; dry-run on Day 5).
#
#   sequence -> simulation -> reconstruction -> post-processing -> analysis
#
# Run inside the container, from anywhere:   sh ~/team/run_pipeline.sh [OUT_DIR]
# Every stage reads and writes the stage contract files (stages/*/README.md) in OUT_DIR.
# Runtime and peak memory break ties in the final ranking: each stage is timed with python.
#
# Noise (Day 5 problem 4): the simulation holds none, so a complex Gaussian noise of sigma NOISE_SIGMA (k-space
# units, per channel) is added to the raw data after it. 107 gives SNR 25 at b = 0 in the phantom (day5/noise/).
# DIFFUSION=m2 sh run_pipeline.sh  builds the flow-compensated reference (problem 1: no flow artefact, but no IVIM flow decay).
# NOISE_SIGMA=0 sh run_pipeline.sh  runs noise-free (to test that static tissue equals b = 0), and skips denoising.
set -eu
export OMP_NUM_THREADS=1          # one thread per process: avoids the oversubscription found on Day 3
NOISE_SIGMA="${NOISE_SIGMA:-107}"
DIFFUSION="${DIFFUSION:-mono}"   # mono (default) | m2: velocity+acceleration-compensated encoding (problem 1)
REPO="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HOME/data/team05_pipeline_run}"
mkdir -p "$OUT"
LOG="$OUT/timing.log"; : > "$LOG"

stage() {   # stage <name> <command...>: runs it, records wall time and peak memory
  name=$1; shift
  echo "=== $name"
  # (no python in the container: python measures wall time and the children's peak RSS)
  python3 -c 'import resource, subprocess, sys, time
t = time.time(); rc = subprocess.call(sys.argv[3:])
kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
open(sys.argv[2], "a").write(f"{sys.argv[1]:16s} {time.time() - t:8.1f} s {kb / 1024:8.0f} MB peak\n")
sys.exit(rc)' "$name" "$LOG" "$@"
}

# 1. Sequence (day 1): -> sequence.seq, bvals, bvecs
stage sequence python3 "$REPO/day1/sequence/make_sequence.py" --out "$OUT" --diffusion "$DIFFUSION"

# 2. Simulation (day 2): sequence.seq + phantom -> raw_clean.mrd (noise-free), + noise -> raw.mrd
#    raw_clean.mrd stays as a ground truth: day5/noise/check_noise.py scores the noise and the denoising with it
stage simulation julia --project=/opt/julia/env "$REPO/day2/simulation/make_raw.jl" \
  "$OUT/sequence.seq" "$OUT/bvals" "$OUT/raw_clean.mrd"
stage noise python3 "$REPO/day2/simulation/add_noise.py" "$OUT/raw_clean.mrd" "$OUT/raw.mrd" \
  --sigma "$NOISE_SIGMA" --seed 5

# 3. Reconstruction (day 2): raw.mrd -> dwi.nii.gz
mkdir -p "$OUT/recon"
stage reconstruction python3 "$REPO/day2/reconstruction/reconstruct_dwi.py" "$OUT/raw.mrd" "$OUT/recon/dwi.nii.gz" \
  --seq "$OUT/sequence.seq" --bvals "$OUT/bvals"
cp "$OUT/bvals" "$OUT/bvecs" "$OUT/recon/"

# 4. Post-processing (day 3): denoising, then motion correction + rejection -> corrected dwi.nii.gz, bvals, bvecs
#    Denoising first: against the noise-free run it beat denoising after motion correction on 3 noise seeds
#    (resampling mixes the noise between voxels). genpca with sigma from the air: MP-PCA underestimated sigma by
#    35 % on this reconstruction's correlated noise. No noise-floor correction here: analyze.py does it (never twice).
DEN_SIGMA=auto; [ "$NOISE_SIGMA" = 0 ] && DEN_SIGMA=0   # noise-free run: copy (the air holds ghosts, not noise)
stage denoising python3 "$REPO/day3/denoising/denoise_dwi.py" --dwi "$OUT/recon/dwi.nii.gz" \
  --bvals "$OUT/recon/bvals" --bvecs "$OUT/recon/bvecs" --out "$OUT/denoised" \
  --method genpca --sigma "$DEN_SIGMA" --no-correction
stage postprocessing python3 "$REPO/day3/motion/motion_correct.py" --in "$OUT/denoised" --out "$OUT/post" --method b0

# 5. Analysis (day 4): -> adc.nii.gz, metrics.json (+ placenta_mask.nii.gz)
#    day4/analysis/analyze.py (Sabian): ADC, D, f maps + metrics.json
#    The phantom has no diffusion: phantom_labels.py marks static tissue (true ADC 0) and the blood space (flow only),
#    so metrics.json scores each against its own target (static_*, blood_*). Scoring only, but timed: the
#    organisers time the whole script, so timing.log should add up to it.
stage labels python3 "$REPO/day4/analysis/phantom_labels.py" --like "$OUT/recon/dwi.nii.gz" --out "$OUT/labels.nii.gz"
stage analysis python3 "$REPO/day4/analysis/analyze.py" --in "$OUT/post" --out "$OUT/analysis" \
  --labels "$OUT/labels.nii.gz"

# 6. QC flags (task 11): adds a "qc" block to analysis/metrics.json (+ analysis/qc.json). Each check keeps its value,
#    limit and status (pass / flag / not_applicable / missing); it informs and never stops the run.
stage qc python3 "$REPO/day4/qc/pipeline_flags.py" --run "$OUT"

echo; echo "=== timing (wall s, peak KB)"; cat "$LOG"
