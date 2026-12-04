set -euo pipefail
wd=$(pwd)
redoall=${1:-0}
if [[ $redoall == "h" ]]; then
    echo "bash run_pipeline.sh [redoall [no_motion]]"
    exit 0
fi
no_motion=${2:-0}
if [[ ! -f "$wd/sequence/sequence.seq" || $redoall -eq 1 ]]; then
    cd $wd/sequence
    python build_seq.py
else
    echo "Sequence already exists, skipping..."
fi

if [[ ! -f "$wd/simulation/raw_exports/raw.mrd" || $redoall -eq 1 ]]; then
    cd $wd/simulation
    julia --project="/opt/julia/env" simulation.jl "$no_motion"
else
    echo "Simulation already exists, skipping..."
fi

if [[ ! -f "$wd/reconstruction/dwi.nii.gz" || $redoall -eq 1 ]]; then
    cd $wd/reconstruction
    julia --project="/opt/julia/env" exporter.jl
    bash pack_exports.sh
    python reconstruction.py
else
    echo "Reconstruction already exists, skipping..."
fi

if [[ ! -f "$wd/postprocessing/dwi.nii.gz" || $redoall -eq 1 ]]; then
    cd $wd/postprocessing
    python moco_denoise.py
else
    echo "Postprocessing already exists, skipping..."
fi

if [[ ! -f "$wd/analysis/dwi.nii.gz" || $redoall -eq 1 ]]; then
    echo "Analysis not implemented yet, skipping..."
else
    echo "Analysis already exists, skipping..."
fi
