#!/bin/bash
# ---------------------------------------------------------------------------
# Pattern B: bash fan-out loop. One `sbatch --wrap` per config file.
#
#   bash templates/submit_loop.sh --config-dir <dir> [options]
#
# This mirrors the existing catalogue.sh / injection_catalogue.sh launchers,
# but with parameterised paths so it drops into any project. It issues N
# independent sbatch calls (N unrelated job IDs). For large uniform sweeps,
# prefer the job-array launcher (submit_array.sh) — one job ID, built-in
# throttling.
#
# Options:
#   --config-dir DIR    directory of *.json configs to submit            (required)
#   --glob PATTERN      filename glob within DIR            (default: *.json)
#   --entrypoint PATH   python script to run per config     (default: catalogue/run_event.py)
#   --outbase DIR       results go to <outbase>/<event>/    (default: results/run)
#   --time HH:MM:SS     walltime per job                    (default: 01:00:00)
#   --extra "ARGS"      extra args appended to the python entrypoint
#   --dry-run           print what would be submitted, submit nothing
# ---------------------------------------------------------------------------
set -euo pipefail

PROJECTDIR="${PROJECTDIR:-/projects/u6hi}"

CONFIG_DIR=""
GLOB="*.json"
ENTRYPOINT="catalogue/run_event.py"
OUTBASE="results/run"
WALLTIME="01:00:00"
EXTRA_ARGS=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --config-dir) CONFIG_DIR="$2"; shift 2 ;;
        --glob)       GLOB="$2"; shift 2 ;;
        --entrypoint) ENTRYPOINT="$2"; shift 2 ;;
        --outbase)    OUTBASE="$2"; shift 2 ;;
        --time)       WALLTIME="$2"; shift 2 ;;
        --extra)      EXTRA_ARGS="$2"; shift 2 ;;
        --dry-run)    DRY_RUN=true; shift ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

[[ -n "$CONFIG_DIR" ]] || { echo "ERROR: --config-dir is required" >&2; exit 1; }
[[ -d "$CONFIG_DIR" ]] || { echo "ERROR: no such dir: $CONFIG_DIR" >&2; exit 1; }

CACHE="$PROJECTDIR/uv/cache"
TMP="$PROJECTDIR/.tmp/$USER"

COUNT=0
shopt -s nullglob
for config in "$CONFIG_DIR"/$GLOB; do
    event="$(basename "${config%.json}")"
    outdir="$OUTBASE/$event"
    mkdir -p "$outdir"

    if $DRY_RUN; then
        echo "[dry-run] $event ($WALLTIME): srun uv run python $ENTRYPOINT $config --outdir $outdir$EXTRA_ARGS"
    else
        sbatch \
            --job-name="$event" \
            --output="$outdir/slurm_%j.out" \
            --gpus=1 --ntasks=1 --time="$WALLTIME" \
            --export="ALL,UV_CACHE_DIR=$CACHE,TMPDIR=$TMP" \
            --wrap="mkdir -p $TMP && srun uv run python $ENTRYPOINT $config --outdir $outdir$EXTRA_ARGS"
    fi
    COUNT=$((COUNT + 1))
done

echo "${DRY_RUN:+[dry-run] }Submitted $COUNT jobs from $CONFIG_DIR (walltime=$WALLTIME, outbase=$OUTBASE)"
