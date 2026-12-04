#!/bin/sh
# Day 3, stream 2 (classical motion correction): reproduce every result in README.md.
# Run in the container, from this folder:   sh run_all.sh        (about 25 min on CPU)
#
# Needs: day2/reconstruction/runs/motion_dummy_trs (simulate_motion_dummy_trs.jl, then
# reconstruct.py --no-ghost-correction, see README), day3/shared, ~/material/data/dvf.mat.
set -e
cd "$(dirname "$0")"
IN=../../day2/reconstruction/runs/motion_dummy_trs

# 1. ground-truth motion per volume (from the MRD timestamps and the organisers' DVFs)
python3 truth.py | tail -1

# 2. the pipeline output: rigid registration to b = 0 + rejection, on the noise-free run
python3 motion_correct.py --in $IN --method b0 --out output

# 3. comparison runs: noise-free, then Rician noise at SNR 20 / 10 (seed 42 = shared noise)
for m in none b0 model; do
  python3 motion_correct.py --in $IN --method $m --out output/runs/nonoise_$m > /dev/null
done
python3 make_noisy_motion.py --snr 20 10 --seeds 42 1 2 3
for d in output/noisy_motion/*/; do
  for m in b0 model; do
    python3 motion_correct.py --in "$d" --method $m --out "output/runs/$(basename "$d")_$m" > /dev/null
  done
done

# 4. scores -> results/scores.md
mkdir -p results
{
  echo "# Motion correction scores"
  echo
  echo "## Displacement error against the true motion (noise-free run)"
  echo '```'
  python3 score_motion.py output/runs/nonoise_none output/runs/nonoise_b0 output/runs/nonoise_model
  echo '```'
  echo
  echo "## Images against the motion-free truth (day3/shared/score.py functions)"
  echo '```'
  python3 score_images.py $IN output/runs/nonoise_none output/runs/nonoise_b0 output/runs/nonoise_model
  python3 score_images.py output/noisy_motion/snr20_s42 output/runs/snr20_s42_b0 output/runs/snr20_s42_model
  python3 score_images.py output/noisy_motion/snr10_s42 output/runs/snr10_s42_b0 output/runs/snr10_s42_model
  echo '```'
  echo
  echo "## Robustness to noise (4 noise seeds per SNR)"
  echo
  python3 summarise_noise.py
} > results/scores.md
cat results/scores.md
