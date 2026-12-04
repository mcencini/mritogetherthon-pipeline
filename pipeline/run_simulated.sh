#!/usr/bin/env bash
set -euo pipefail
TEAM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT=""; CONFIG=""; CANDIDATES=""; PHANTOM_DIR="${HOME}/material/data/phantoms"
REALDATA=0; REAL_ROOT=""; BRAIN_INPUT=""; QC_PROTOCOL=""; MAX_FIT_VOXELS=0; MAX_SHIFT=2
KEEP=3; SNR=30; SEED=42; THREADS=2; FAT=none; DIRECTIONS=single; MOTION=flow; POCS=24; INTERPOLATION=kaiser; THRESHOLD=0.1; TE_MS=60
usage(){ cat <<'EOF'
Usage: bash run_pipeline.sh [options]
  --output DIR          New output directory (default: outputs/run_TIMESTAMP)
  --config JSON         Day 1 sequence configuration
  --candidates FILE     One-dimensional candidate b-value file (s/mm²)
  --keep N              Number of TADRED-selected measurements (default 3)
  --snr NUMBER          Optimisation simulation SNR (default 30)
  --seed N              Reproducible optimisation seed (default 42)
  --threads N           Optimisation CPU threads (default 2; Koma uses 1)
  --fat METHOD          none, chess, spir, spair, stir (default none)
  --directions MODE     single or six (default single)
  --motion MODE         flow or static (default flow)
  --phantom-dir DIR     Organiser phantom directory (default ~/material/data/phantoms)
  --pocs N              Partial-Fourier iterations (default 24)
  --interpolation MODE  kaiser or sinc (default kaiser)
  --te-ms NUMBER        Fixed TE in milliseconds (default 60)
  --mask-threshold F    Signal-mask threshold as fraction of b0 p99 (default .1)
  --realdata            Reconstruct real brain and analyse a separate real placenta scan
  --real-root DIR       Multi-echo placenta scan root (default: auto-detect under HOME)
  --brain-input FILE    Organiser brain raw .npz (default: bundled Day 2 data)
  --qc-protocol FILE    Optional DTIPlayground protocol YAML
  --max-fit-voxels N    Limit real placenta fits for testing (default 0: all mask voxels)
  --max-shift-voxels N  Maximum accepted within-shell translation per axis (default 2)
  --help                Show this help
The default is a single-slice single-echo research demonstration. It produces
an apparent ADC and exploratory signal mask; it is not a clinical DTI/T2 or
placenta segmentation pipeline. Existing output directories are never reused.
EOF
}
while (($#)); do
 case "$1" in
  --help|-h) usage; exit 0;;
  --realdata) REALDATA=1; shift;;
  --output|--config|--candidates|--keep|--snr|--seed|--threads|--fat|--directions|--motion|--phantom-dir|--pocs|--interpolation|--mask-threshold|--te-ms|--team|--real-root|--brain-input|--qc-protocol|--max-fit-voxels|--max-shift-voxels)
   (($# >= 2)) || { echo "Missing value for $1" >&2; exit 2; }
   key="$1"; val="$2"; shift 2
   case "$key" in
    --output) OUTPUT="$val";; --config) CONFIG="$val";; --candidates) CANDIDATES="$val";;
    --keep) KEEP="$val";; --snr) SNR="$val";; --seed) SEED="$val";; --threads) THREADS="$val";;
    --fat) FAT="$val";; --directions) DIRECTIONS="$val";; --motion) MOTION="$val";;
    --phantom-dir) PHANTOM_DIR="$val";; --pocs) POCS="$val";; --interpolation) INTERPOLATION="$val";; --te-ms) TE_MS="$val";; --mask-threshold) THRESHOLD="$val";;
    --team) TEAM_DIR="$val";; --real-root) REAL_ROOT="$val";; --brain-input) BRAIN_INPUT="$val";;
    --qc-protocol) QC_PROTOCOL="$val";; --max-fit-voxels) MAX_FIT_VOXELS="$val";; --max-shift-voxels) MAX_SHIFT="$val";;
   esac;;
  *) echo "Unknown option: $1" >&2; usage >&2; exit 2;;
 esac
done
TEAM_DIR="$(cd "$TEAM_DIR" && pwd)"
# In the repository the helper scripts live under pipeline/; the --team option
# also permits testing an independent staged copy of these scripts.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "$SCRIPT_DIR/pipeline" ]]; then CODE="$SCRIPT_DIR/pipeline"; else CODE="$SCRIPT_DIR"; fi
CONFIG="${CONFIG:-$TEAM_DIR/day1/pulseq/configs/placenta_dti.json}"
OUTPUT="${OUTPUT:-$TEAM_DIR/outputs/run_$(date +%Y%m%d_%H%M%S)}"
[[ ! -e "$OUTPUT" ]] || { echo "Output already exists: $OUTPUT" >&2; exit 2; }
case "$DIRECTIONS" in single|six) ;; *) echo 'Invalid --directions' >&2; exit 2;; esac
case "$MOTION" in flow|static) ;; *) echo 'Invalid --motion' >&2; exit 2;; esac
case "$INTERPOLATION" in kaiser|sinc) ;; *) echo 'Invalid --interpolation' >&2; exit 2;; esac
case "$FAT" in none|chess|spir|spair|stir) ;; *) echo 'Invalid --fat' >&2; exit 2;; esac
[[ -f "$CONFIG" ]] || { echo "Missing config: $CONFIG" >&2; exit 2; }
for command in python julia; do command -v "$command" >/dev/null || { echo "Missing $command" >&2; exit 1; }; done
if (( REALDATA )); then
 if [[ -z "$REAL_ROOT" ]]; then
  for candidate in "$HOME/data/zebra-placenta" "$HOME/Hannover/scan" "$HOME/material/data/zebra-placenta"; do
   if [[ -d "$candidate" ]] && find "$candidate" -name 'grad_echo*.txt' -print -quit | grep -q .; then REAL_ROOT="$candidate"; break; fi
  done
 fi
 [[ -n "$REAL_ROOT" && -d "$REAL_ROOT" ]] || { echo 'Real placenta data not found. Set --real-root to the organisers multi-echo scan folder.' >&2; exit 1; }
 find "$REAL_ROOT" -name 'grad_echo*.txt' -print -quit | grep -q . || { echo "No grad_echo*.txt found under $REAL_ROOT" >&2; exit 1; }
 BRAIN_INPUT="${BRAIN_INPUT:-$TEAM_DIR/day2/reconstruction/data/brain_dwi_epi.npz}"
 [[ -f "$BRAIN_INPUT" ]] || { echo "Real brain input not found: $BRAIN_INPUT" >&2; exit 1; }
 [[ -z "$QC_PROTOCOL" || -f "$QC_PROTOCOL" ]] || { echo "QC protocol not found: $QC_PROTOCOL" >&2; exit 1; }
 for command in bart dmriprep; do command -v "$command" >/dev/null || { echo "Missing $command" >&2; exit 1; }; done
fi
mkdir -p "$OUTPUT"; OUTPUT="$(cd "$OUTPUT" && pwd)"
mkdir -p "$OUTPUT/inputs"
for name in ivs.phantom outer.phantom; do
 if [[ -f "$PHANTOM_DIR/$name" ]]; then ln -s "$(cd "$PHANTOM_DIR" && pwd)/$name" "$OUTPUT/inputs/$name"
 else
  command -v curl >/dev/null || { echo 'curl required to download phantom' >&2; exit 1; }
  echo "Downloading $name from Zenodo"
  curl --fail --location --retry 3 --output "$OUTPUT/inputs/$name.part" "https://zenodo.org/records/24591782/files/$name?download=1"
  mv "$OUTPUT/inputs/$name.part" "$OUTPUT/inputs/$name"
 fi
done
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="$THREADS"
opt=(python "$CODE/optimise.py" --out "$OUTPUT/01_optimisation" --keep "$KEEP" --snr "$SNR" --seed "$SEED" --threads "$THREADS")
if [[ -n "$CANDIDATES" ]]; then opt+=(--candidates "$CANDIDATES"); fi
printf '\n[1/5] Optimising b-values\n'; "${opt[@]}"
printf '\n[2/5] Compiling Pulseq sequences\n'
compile=(python "$CODE/compile.py" --team "$TEAM_DIR" --out "$OUTPUT/02_sequence" --config "$CONFIG" --bvals "$OUTPUT/01_optimisation/optimisation.json" --fat "$FAT" --directions "$DIRECTIONS")
compile+=(--te-ms "$TE_MS")
"${compile[@]}"
printf '\n[3/5] Simulating raw acquisitions\n'; julia --startup-file=no "$CODE/simulate.jl" "$OUTPUT/03_raw" "$OUTPUT/02_sequence/sequence_list.tsv" "$OUTPUT/inputs" "$MOTION"
if (( REALDATA )); then
 printf '\n[4/5] Reconstructing organiser real brain acquisition\n'
 python "$CODE/real_brain.py" --team "$TEAM_DIR" --input "$BRAIN_INPUT" --out "$OUTPUT/04_real_brain"
 printf '\n[5/5] Motion-correcting and analysing separate real placenta acquisition\n'
 real=(python "$CODE/real_zebra.py" --team "$TEAM_DIR" --input "$REAL_ROOT" --out "$OUTPUT/05_real_placenta" --threads "$THREADS" --max-fit-voxels "$MAX_FIT_VOXELS" --max-shift-voxels "$MAX_SHIFT")
 if [[ -n "$QC_PROTOCOL" ]]; then real+=(--qc-protocol "$QC_PROTOCOL"); fi
 "${real[@]}"
 printf '\nReal-data pipeline finished: %s\n' "$OUTPUT"
 exit 0
fi
python "$CODE/reconstruct.py" --sequence "$OUTPUT/02_sequence" --raw "$OUTPUT/03_raw" --out "$OUTPUT/03_reconstruction" --pocs "$POCS" --interpolation "$INTERPOLATION"
printf '\n[4/5 and 5/5] Fitting ADC and analysing QC/mask\n'; python "$CODE/model_analysis.py" --sequence "$OUTPUT/02_sequence" --recon "$OUTPUT/03_reconstruction" --model "$OUTPUT/04_model" --analysis "$OUTPUT/05_analysis" --threshold "$THRESHOLD"
printf '\nGenerating intermediate plots\n'; python "$CODE/plot_intermediates.py" "$OUTPUT"
printf '\nPipeline finished: %s\n' "$OUTPUT"
