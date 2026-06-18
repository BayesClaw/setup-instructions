#!/bin/bash
# ---------------------------------------------------------------------------
# Single GPU job on Isambard AI Phase 2 (Slurm + uv).
#
#   sbatch templates/single_job.sbatch <config.json> [outdir]
#
# Submits ONE event/config to ONE GH200 GPU. Use this for debugging, a one-off
# run, or as the unit a launcher submits. For many configs, prefer the job-array
# template (submit_array.sbatch).
#
# Per-GPU defaults on workq give you 72 cores + 115 GB automatically, so we only
# request the GPU and a walltime.
# ---------------------------------------------------------------------------
#SBATCH --job-name=gpu_single
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --output=slurm_%j.out
# Partition is 'workq' by default; account 'brics.u6hi' by default. Override if needed:
# #SBATCH --partition=workq
# #SBATCH --account=brics.u6hi

set -euo pipefail

# --- per-project config: change PROJECTDIR for a different project -----------
PROJECTDIR="${PROJECTDIR:-/projects/u6hi}"

CONFIG="${1:?usage: sbatch single_job.sbatch <config.json> [outdir]}"
OUTDIR="${2:-results/$(basename "${CONFIG%.json}")}"
ENTRYPOINT="${ENTRYPOINT:-catalogue/run_event.py}"

# --- shared uv environment + Isambard-required temp/cache redirects ----------
# Prefer the project's single source of truth if it exists:
[ -f "$PROJECTDIR/uv/env.sh" ] && source "$PROJECTDIR/uv/env.sh"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PROJECTDIR/uv/cache}"   # shared wheel cache
export TMPDIR="${TMPDIR:-$PROJECTDIR/.tmp/$USER}"             # nodes have TmpDisk=0
mkdir -p "$TMPDIR" "$OUTDIR"

echo ">> node=$(hostname)  gpu=$CUDA_VISIBLE_DEVICES  config=$CONFIG  outdir=$OUTDIR"
echo ">> UV_CACHE_DIR=$UV_CACHE_DIR  TMPDIR=$TMPDIR"

srun uv run python "$ENTRYPOINT" "$CONFIG" --outdir "$OUTDIR"
