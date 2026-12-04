set -euo pipefail
while read -ra bvals ; do
    tot_b=${#bvals[@]}
    break
done < /home/mri/team/stages/sequence/bvals

python helpers/prep_input.py
for ((i=9;i<=tot_b;i+=3)); do
    size=$(echo "$i $tot_b" | awk '{print $1 / $2}')
    echo "Optimising with $i b-values ($size of total)"
    PYTHONUNBUFFERED=1 edmri-optimise --example ADW${i} \
    --config /home/mri/team/stages/analysis/optimise_default.yaml \
    data.input=full_signals.npy data.target=full_targets.npy data.superdesign=/home/mri/team/stages/sequence/bvals \
    optimisation.protocol_size=${size}

done

python helpers/evaluate.py ${i}
echo "\t1. Check /home/mri/team/stages/analysis/rmse_vs_bvals.png for the RMSE vs b-values plot (normalised)\n\t2. Choose a number you like, the b-values are in /opt/ED_MRI/results/optimisation/examples/ADW##/tadred_results/optimised_protocol.txt (## the winning number of bvalues)\n\t3. Copy them in /home/mri/team/stages/sequence/build_seq.py (variable \"optimal_bvalues\"), set \"line 66: b_values = optimal_bvalues\"\n\t4. Re-run the pipeline to get the final results."