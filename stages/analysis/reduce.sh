set -euo pipefail

python helpers/prep_input.py
for i in {5..18..2}; do
    PYTHONUNBUFFERED=1 edmri-optimise --force --example ADW${i} \
    --config optimise_default.yaml \
    data.input=full_signals.npy data.target=full_targets.npy data.superdesign=/home/mri/team/stages/sequence/bvals \
    optimisation.protocol_size=${i}

    python helpers/evaluate.py ${i}
done