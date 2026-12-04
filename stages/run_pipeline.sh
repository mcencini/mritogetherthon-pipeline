set -euo pipefail
wd=$(pwd)
redoall=${1:-0}
many_b=${1:-0}

if [[ $redoall == "h" ]]; then
    echo "bash run_pipeline.sh [redoall [no_motion [many_b]]]"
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
    cd $wd/analysis
    if [[ $many_b -eq 1 ]]; then
        python full_b0.py
    else
        python optimal_b.py
    fi
else
    echo "Analysis already exists, skipping..."
fi
