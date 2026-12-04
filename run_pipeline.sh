#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
output=${1:-"$root/outputs/final"}
material=${MATERIAL_DIR:-"$HOME/material"}
export MPLBACKEND=Agg WORKSHOP_NO_VENV=1

printf '\n[1/5] Sequence\n'
python3 "$root/stages/sequence/run.py" "$output/sequence"
printf '\n[2/5] Simulation\n'
julia --project=/opt/julia/env "$root/stages/simulation/run.jl" "$output/sequence" "$output/simulation" "$material"
printf '\n[3/5] Reconstruction\n'
python3 "$root/stages/reconstruction/run.py" "$output/sequence" "$output/simulation" "$output/reconstruction"
printf '\n[4/5] Post-processing\n'
python3 "$root/stages/postprocessing/run.py" "$output/reconstruction" "$output/sequence" "$output/postprocessing"
printf '\n[5/5] Analysis\n'
python3 "$root/stages/analysis/run.py" "$output/postprocessing" "$output/sequence" "$output/analysis"
printf '\nFinal results: %s\n' "$output/analysis"
