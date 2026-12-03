wd = $(pwd)
cd /home/mri/team/day2/reconstruction

while read -r bvals ; do
    for b in $bvals; do
        python preparation/generate_acquisitions.py \
           --koma-pair \
           /home/mri/team/stages/reconstruction/exports/b0 \
           /home/mri/team/stages/reconstruction/exports/b${b} \
           --pair-output /home/mri/team/stages/reconstruction/exports/pair_0_${b}.npz
    done
done < /home/mri/team/stages/sequence/bvals
cd $wd