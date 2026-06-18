#!/bin/bash
# ---------------------------------------------------------------------------
# Launcher for the Slurm job-array body (submit_array.sbatch).
#
#   bash templates/submit_array.sh --manifest <file> [options]
#
# Submits one array per <= 1001 configs (MaxArraySize on this cluster is 1001).
# For larger manifests it auto-chunks into several arrays using OFFSET.
#
# Options:
#   --manifest FILE     file with one config path per line                (required)
#   --entrypoint PATH   python script to run per config   (default: catalogue/run_event.py)
#   --outbase DIR       results go to <outbase>/<event>/  (default: results/run)
#   --time HH:MM:SS     walltime per task                 (default: 01:00:00)
#   --throttle N        max concurrent tasks (--array %N) (default: 50)
#   --jobname NAME      Slurm job name                    (default: array)
#   --logdir DIR        where slurm_*.out go              (default: <outbase>/_logs)
#   --extra "ARGS"      extra args appended to the entrypoint
#   --dry-run           print the sbatch command(s), submit nothing
# ---------------------------------------------------------------------------
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECTDIR="${PROJECTDIR:-/projects/u6hi}"
MAX_ARRAY=1001                       # cluster MaxArraySize

MANIFEST=""
ENTRYPOINT="catalogue/run_event.py"
OUTBASE="results/run"
WALLTIME="01:00:00"
THROTTLE=50
JOBNAME="array"
LOGDIR=""
EXTRA_ARGS=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --manifest)   MANIFEST="$2"; shift 2 ;;
        --entrypoint) ENTRYPOINT="$2"; shift 2 ;;
        --outbase)    OUTBASE="$2"; shift 2 ;;
        --time)       WALLTIME="$2"; shift 2 ;;
        --throttle)   THROTTLE="$2"; shift 2 ;;
        --jobname)    JOBNAME="$2"; shift 2 ;;
        --logdir)     LOGDIR="$2"; shift 2 ;;
        --extra)      EXTRA_ARGS="$2"; shift 2 ;;
        --dry-run)    DRY_RUN=true; shift ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

[[ -n "$MANIFEST" ]] || { echo "ERROR: --manifest is required" >&2; exit 1; }
[[ -f "$MANIFEST" ]] || { echo "ERROR: no such manifest: $MANIFEST" >&2; exit 1; }

N=$(grep -cve '^[[:space:]]*$' "$MANIFEST")          # non-blank lines
[[ "$N" -gt 0 ]] || { echo "ERROR: manifest is empty" >&2; exit 1; }
LOGDIR="${LOGDIR:-$OUTBASE/_logs}"
mkdir -p "$OUTBASE" "$LOGDIR"

echo ">> manifest=$MANIFEST  configs=$N"
echo ">> entrypoint=$ENTRYPOINT  outbase=$OUTBASE  walltime=$WALLTIME  throttle=$THROTTLE"
echo ">> chunks of <= $MAX_ARRAY tasks; logs -> $LOGDIR"

# Submit in chunks of MAX_ARRAY, advancing OFFSET each time.
offset=0
chunk=0
while [[ "$offset" -lt "$N" ]]; do
    remaining=$(( N - offset ))
    size=$(( remaining < MAX_ARRAY ? remaining : MAX_ARRAY ))
    last=$(( size - 1 ))
    chunk=$(( chunk + 1 ))

    cmd=( sbatch
        --job-name="$JOBNAME"
        --array="0-${last}%${THROTTLE}"
        --time="$WALLTIME"
        --gpus=1 --ntasks=1
        --output="$LOGDIR/${JOBNAME}_%A_%a.out"
        --export="ALL,PROJECTDIR=$PROJECTDIR,MANIFEST=$MANIFEST,ENTRYPOINT=$ENTRYPOINT,OUTBASE=$OUTBASE,OFFSET=$offset,EXTRA_ARGS=$EXTRA_ARGS"
        "$HERE/submit_array.sbatch" )

    if $DRY_RUN; then
        echo "[dry-run] chunk $chunk (offset=$offset, tasks=$size):"
        printf '    %q ' "${cmd[@]}"; echo
    else
        "${cmd[@]}"
    fi
    offset=$(( offset + size ))
done

echo "${DRY_RUN:+[dry-run] }Done: $N configs across $chunk array(s)."
