#!/usr/bin/env bash
# Run in the TogetherThon Docker environment.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ${1:-} == "--help" ]]; then
    printf '%s\n' 'Usage: ./run_pipeline.sh [empty-output-directory] (default output/ is overwritten)' \
        'Optional environment: PHANTOM_DIR, DATASET (flow_only, flow_breathing or all_motion; default all_motion).'
    exit 0
fi
if (( $# > 1 )); then
    printf 'Expected at most one output directory.\n' >&2
    exit 2
fi
dataset=${DATASET:-all_motion}
case "$dataset" in
    flow_only) raw_relative=raw_flow_only_single_file/flow_only.mrd ;;
    flow_breathing) raw_relative=raw_breathing/flow_breathing.mrd ;;
    all_motion) raw_relative=raw_all_motion/all_motion.mrd ;;
    *) printf 'DATASET must be flow_only, flow_breathing or all_motion.\n' >&2; exit 2 ;;
esac
destination=${1:-"$root/output"}
if (( $# == 0 )); then
    # Only the fixed default directory may be cleared automatically.
    if [[ -L "$destination" || ( -e "$destination" && ! -d "$destination" ) ]]; then
        printf 'Default output must be a real directory, not a symlink or file: %s\n' "$destination" >&2
        exit 2
    fi
    if [[ -d "$destination" ]] && [[ -n $(find "$destination" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
        printf 'Overwriting existing pipeline results in %s\n' "$destination"
        find "$destination" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +
    fi
fi
mkdir -p "$destination"
output=$(cd -- "$destination" && pwd)
if [[ -n $(find "$output" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
    printf 'Custom output directory must be empty: %s. Choose a new directory to preserve previous results.\n' "$output" >&2
    exit 2
fi
mkdir -p "$output"/{sequence,simulation,recon,postprocessing,analysis}
exec > >(tee "$output/pipeline.log") 2>&1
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
python3 "$root/day1/export_sequence.py" --n-slices 1 --output-dir "$output/sequence"
inputs=(--team-dir "$root" --dataset "$dataset" --sequence "$output/sequence/sequence.seq"
        --bvals "$output/sequence/bvals" --bvecs "$output/sequence/bvecs")
printf '\nDay 2: simulation and reconstruction (%s)\n' "$dataset"
julia --project=/opt/julia/env "$root/day2/simulation/simulate_dwi.jl" "${inputs[@]}" \
    --phantom-dir "$phantoms" --output-dir "$output/simulation" --progress
raw="$output/simulation/raw.mrd"
# Preserve a standard raw.mrd handoff without rewriting ideal-trajectory metadata.
cp "$output/simulation/$raw_relative" "$raw"
julia --project=/opt/julia/env "$root/day2/reconstruction/export_raw_to_koma.jl" "${inputs[@]}" \
    --raw-file "$raw" --output-dir "$output/recon/koma_exports"
python3 "$root/day2/reconstruction/reconstruct_dwi.py" --team-dir "$root" --datasets "$dataset" \
    --sequence "$output/sequence/sequence.seq" --bvals "$output/sequence/bvals" --bvecs "$output/sequence/bvecs" \
    --exports-dir "$output/recon/koma_exports" --output-dir "$output/recon"
printf '\nDay 3: motion correction\n'
python3 "$root/day3/day2-motion-correction/moco.py" \
    --input-dir "$output/recon/$dataset" --sequence "$output/sequence/sequence.seq" \
    --output-dir "$output/postprocessing" --iterations 5 --model mono
cp "$output/postprocessing/corrected.nii.gz" "$output/postprocessing/dwi.nii.gz"
printf '\nDay 3: denoising after motion correction\n'
python3 "$root/day3/ivim-denoise-fit/denoise.py" --input-dir "$output/postprocessing" --output-dir "$output/postprocessing/denoised"
printf '\nDay 4: directional ADC\n'
python3 "$root/day4/fit_adc.py" --input-dir "$output/postprocessing/denoised" --output-dir "$output/analysis"
printf '\nComplete: %s\n' "$output"
