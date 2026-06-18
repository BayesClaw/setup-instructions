#!/bin/bash
# ---------------------------------------------------------------------------
# Pattern C: Slurm JOB ARRAY body. One array task per line of a manifest file.
#
# You normally submit this via the launcher `submit_array.sh`, which fills in
# the --array range and exports MANIFEST/ENTRYPOINT/OUTBASE. To submit by hand:
#
#   sbatch --array=0-99%50 \
#          --export=ALL,MANIFEST=manifest.txt,ENTRYPOINT=catalogue/run_event.py,OUTBASE=results/run \
#          templates/submit_array.sbatch
#
# Each task maps $SLURM_ARRAY_TASK_ID (+ optional $OFFSET) to one config line.
# Per-GPU defaults give 72 cores + 115 GB; we only request the GPU + walltime.
# ---------------------------------------------------------------------------
#SBATCH --job-name=gpu_array
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --output=%x_%A_%a.out      # <jobname>_<arrayjobid>_<taskidx>.out (overridable by launcher)

set -euo pipefail

PROJECTDIR="${PROJECTDIR:-/projects/u6hi}"
MANIFEST="${MANIFEST:?set MANIFEST=<file with one config path per line>}"
ENTRYPOINT="${ENTRYPOINT:-catalogue/run_event.py}"
OUTBASE="${OUTBASE:-results/run}"
OFFSET="${OFFSET:-0}"               # for >1000 configs, submit in chunks (see launcher)
EXTRA_ARGS="${EXTRA_ARGS:-}"

# --- shared uv env + Isambard temp/cache redirects ---------------------------
[ -f "$PROJECTDIR/uv/env.sh" ] && source "$PROJECTDIR/uv/env.sh"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PROJECTDIR/uv/cache}"
export TMPDIR="${TMPDIR:-$PROJECTDIR/.tmp/$USER}"
mkdir -p "$TMPDIR"

# --- pick this task's config -------------------------------------------------
LINE=$(( SLURM_ARRAY_TASK_ID + OFFSET + 1 ))        # sed is 1-indexed
CONFIG=$(sed -n "${LINE}p" "$MANIFEST")
[[ -n "$CONFIG" ]] || { echo "no config at manifest line $LINE — nothing to do"; exit 0; }
[[ -f "$CONFIG" ]] || { echo "ERROR: config not found: $CONFIG" >&2; exit 1; }

event="$(basename "${CONFIG%.json}")"
outdir="$OUTBASE/$event"
mkdir -p "$outdir"

echo ">> task=$SLURM_ARRAY_TASK_ID (offset=$OFFSET) node=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-?}"
echo ">> config=$CONFIG  outdir=$outdir"
echo ">> UV_CACHE_DIR=$UV_CACHE_DIR  TMPDIR=$TMPDIR"

srun uv run python "$ENTRYPOINT" "$CONFIG" --outdir "$outdir" $EXTRA_ARGS
