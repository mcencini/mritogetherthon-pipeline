#!/usr/bin/env bash
# Team 16: the whole pipeline, unattended. Results in $OUT (default ./output).
set -euo pipefail
cd "$(dirname "$0")"
OUT="${OUT:-$PWD/output}"
mkdir -p "$OUT"

echo "== 1. sequence"
python day1/build_sequence.py --out "$OUT"          # sequence.seq, bvals, bvecs

echo "== 2. simulation"
julia --threads=auto --project=/opt/julia/env day2/simulation/simulate.jl \
    --seq "$OUT/sequence.seq" --bvals "$OUT/bvals" --out "$OUT/raw.mrd" --motion full

echo "== 3. reconstruction"
python day2/reconstruction/recon.py --raw "$OUT/raw.mrd" --seq "$OUT/sequence.seq" \
    --bvals "$OUT/bvals" --bvecs "$OUT/bvecs" --out "$OUT/dwi.nii.gz" --png "$OUT/dwi_overview.png"

echo "== 4. postprocessing"       # motion correction + denoising; the stage-3 image is kept as dwi_recon.nii.gz
cp "$OUT/dwi.nii.gz" "$OUT/dwi_recon.nii.gz"
python day3/postprocess.py --dwi "$OUT/dwi_recon.nii.gz" --bvals "$OUT/bvals" --bvecs "$OUT/bvecs" \
    --out "$OUT/dwi.nii.gz" --shifts "$OUT/moco_shifts.csv" --png "$OUT/dwi_postprocess.png"

echo "== 5. analysis"                # adc.nii.gz, metrics.json, adc_se / ivim_f / p_ivim / ... maps
python day4/analyze.py --dwi "$OUT/dwi.nii.gz" --bvals "$OUT/bvals" --bvecs "$OUT/bvecs" \
    --out "$OUT" --png "$OUT/analysis_overview.png"

echo "done: $OUT"
