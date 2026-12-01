set -uo pipefail
wd=$(pwd)
redoall=0

if [[ ! -f "$wd/sequence/sequence.seq" || $redoall -eq 1 ]]; then
    cd $wd/sequence
    python build_seq.py
else
    echo "Sequence already exists, skipping..."
fi

if [[ ! -f "$wd/simulation/raw_exports/raw.mrd" || $redoall -eq 1 ]]; then
    cd $wd/simulation
    julia --project="/opt/julia/env" simulation.jl
else
    echo "Simulation already exists, skipping..."
fi

