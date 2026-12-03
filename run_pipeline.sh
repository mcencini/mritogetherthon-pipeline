#!/usr/bin/env bash
# Run in the TogetherThon Docker environment.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ${1:-} == "--help" ]]; then
    printf '%s\n' 'Usage: ./run_pipeline.sh [new-output-directory]' \
        'Optional environment: PHANTOM_DIR, DATASET (flow_breathing or all_motion).'
    exit 0
fi
if (( $# > 1 )); then
    printf 'Expected at most one output directory.\n' >&2
    exit 2
fi
dataset=${DATASET:-flow_breathing}
case "$dataset" in
    flow_breathing) raw_relative=raw_breathing/flow_breathing.mrd ;;
    all_motion) raw_relative=raw_all_motion/all_motion.mrd ;;
    *) printf 'DATASET must be flow_breathing or all_motion.\n' >&2; exit 2 ;;
esac
if (( $# )); then
    mkdir -p -- "$1"
    output=$(cd -- "$1" && pwd)
    if [[ -n $(find "$output" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
        printf 'Output directory must be empty: %s\n' "$output" >&2
        exit 2
    fi
else
    mkdir -p "$root/outputs"
    output=$(mktemp -d "$root/outputs/pipeline.XXXXXXXX")
fi
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
phantoms=${PHANTOM_DIR:-"$HOME/material/data/phantoms"}
if [[ ! -s "$phantoms/ivs.phantom" || ! -s "$phantoms/outer.phantom" ]]; then
    phantoms="$output/phantoms"
    mkdir -p "$phantoms"
    for name in ivs.phantom outer.phantom; do
        curl -fsSL --retry 3 "https://zenodo.org/records/24591782/files/$name?download=1" -o "$phantoms/$name.part"
        mv "$phantoms/$name.part" "$phantoms/$name"
    done
fi
printf '\nDay 1: sequence\n'
python3 "$root/day1/export_sequence.py" --output-dir "$output/day1"
inputs=(--team-dir "$root" --dataset "$dataset" --sequence "$output/day1/sequence.seq"
        --bvals "$output/day1/bvals" --bvecs "$output/day1/bvecs")
printf '\nDay 2: simulation and reconstruction (%s)\n' "$dataset"
julia --project=/opt/julia/env "$root/day2/simulation/simulate_dwi.jl" "${inputs[@]}" \
    --phantom-dir "$phantoms" --output-dir "$output/day2/simulation"
raw="$output/day2/simulation/raw.mrd"
python3 "$root/day2/simulation/prepare_mrd.py" \
    "$output/day2/simulation/$raw_relative" "$output/day1/sequence.seq" "$raw"
julia --project=/opt/julia/env "$root/day2/reconstruction/export_raw_to_koma.jl" "${inputs[@]}" \
    --raw-file "$raw" --output-dir "$output/day2/koma_exports"
python3 "$root/day2/reconstruction/reconstruct_dwi.py" --team-dir "$root" --datasets "$dataset" \
    --exports-dir "$output/day2/koma_exports" --output-dir "$output/day2/reconstruction"
printf '\nDay 3: motion correction\n'
python3 "$root/day3/day2-motion-correction/selective_day2_moco.py" \
    --input-dir "$output/day2/reconstruction/$dataset" --sequence "$output/day1/sequence.seq" \
    --output-dir "$output/day3"
cp "$output/day3/selected_correction.nii.gz" "$output/day3/dwi.nii.gz"
printf '\nDay 4: directional ADC\n'
python3 "$root/day4/fit_adc.py" --input-dir "$output/day3" --output-dir "$output/day4"
printf '\nComplete: %s\n' "$output"
