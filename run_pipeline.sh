#!/usr/bin/env bash
# MRI TogetherThon 2026 · Team 18 · the whole pipeline, from the sequence to the analysis.
#
# Runs in the TogetherThon environment, from the repository's root (bash run_pipeline.sh), with no one stepping in.
# It reads the organisers' placenta phantoms from ~/material/data/phantoms, and the simulation stage downloads
# phantom-utils (GaussianKick.jl) from the organisers' Zenodo record the first time it runs. Each stage writes its
# contract's files (stages/*/README.md) into its own output folder, where the next stage reads them:
#   1 sequence        day1/sequence/output          sequence.seq, bvals, bvecs
#   2 simulation      day2/simulation/output        raw.mrd, with copies of the sequence's files
#   3 reconstruction  day2/reconstruction/output    dwi.nii.gz, bvals, bvecs
#   4 postprocessing  day3/postprocessing/output    dwi.nii.gz (motion-corrected), bvals, bvecs
#   5 analysis        day4/analysis/output          adc.nii.gz, metrics.json, adc.png
# Then tests/check_contracts.py reads every stage's files back and checks them against the stage contracts.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# The organisers' ~/material has no phantoms (sync-material brings only their notebooks): when they are missing,
# download them from the Zenodo record the simulation stage already uses, with a size check, and hand them over.
if [[ -z "${PHANTOMS:-}" ]]; then
    PHANTOMS="$HOME/material/data/phantoms"
    if [[ ! -s "$PHANTOMS/ivs.phantom" || ! -s "$PHANTOMS/outer.phantom" ]]; then
        PHANTOMS="$PWD/day2/simulation/phantoms"
        mkdir -p "$PHANTOMS"
        for item in ivs.phantom:339486408 outer.phantom:52111; do
            name=${item%%:*} size=${item##*:}
            if [[ "$(stat -c %s "$PHANTOMS/$name" 2>/dev/null || echo 0)" != "$size" ]]; then
                t0=$SECONDS
                # A dropped connection or a stall (under 50 kB/s for a minute) is retried, and the retry resumes
                # from the bytes already on disk (Zenodo serves byte ranges).
                curl --fail --silent --show-error --location --retry 5 --retry-all-errors --retry-delay 10 \
                    --continue-at - --speed-limit 50000 --speed-time 60 \
                    "https://zenodo.org/records/24591782/files/${name}?download=1" -o "$PHANTOMS/$name.part"
                [[ "$(stat -c %s "$PHANTOMS/$name.part")" == "$size" ]] \
                    || { echo "ERROR: $name did not download completely (expected $size bytes)" >&2; exit 1; }
                mv "$PHANTOMS/$name.part" "$PHANTOMS/$name"
                echo "downloaded $name ($size bytes, $((SECONDS - t0)) s)"
            fi
        done
    fi
fi
export PHANTOMS

stage() {
    local name=$1 t0=$SECONDS
    shift
    echo "=== ${name}"
    "$@"
    echo "=== ${name}: $((SECONDS - t0)) s"
}

stage "1 sequence" python3 day1/sequence/make_sequence.py day1/sequence/output
stage "2 simulation" julia day2/simulation/simulate_stage.jl day1/sequence/output day2/simulation/output
stage "3 reconstruction" python3 day2/reconstruction/recon_stage.py day2/simulation/output day2/reconstruction/output
stage "4 postprocessing" python3 day3/postprocessing/postprocess_stage.py day2/reconstruction/output day3/postprocessing/output
stage "5 analysis" python3 day4/analysis/analysis_stage.py day3/postprocessing/output day4/analysis/output
stage "contract check" python3 tests/check_contracts.py --strict
echo "pipeline done in ${SECONDS} s"
