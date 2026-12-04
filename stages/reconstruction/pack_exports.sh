set -euo pipefail

while read -r bvals ; do
    echo "Pairing b-values: $bvals"
    for b in ${bvals:2}; do
        python helpers/generate_acquisitions.py \
           --koma-pair \
           /home/mri/team/stages/reconstruction/exports/b0 \
           /home/mri/team/stages/reconstruction/exports/b${b} \
           --pair-output /home/mri/team/stages/reconstruction/exports/pair_0_${b}.npz
    done
done < /home/mri/team/stages/sequence/bvals
