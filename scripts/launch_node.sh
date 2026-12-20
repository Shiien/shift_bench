#!/bin/bash
# =============================================================================
# Launch parallel GPU workers on one node.
# Usage:
#   NODE_ID=0 NFS_ROOT=/mnt/nfs/pqn_exp LOCAL_SSD=/data/nvme/pqn_exp bash launch_node.sh
#   NODE_ID=1 NFS_ROOT=/mnt/nfs/pqn_exp LOCAL_SSD=/data/nvme/pqn_exp bash launch_node.sh
# Optional:
#   MAX_WAVE=0   (run Wave 0 only; default 6 includes all waves)
#   GPUS="0 1 2 3 4 5 6 7"
#   DRY_RUN=1
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
NODE_ID="${NODE_ID:?Please set NODE_ID=0 or NODE_ID=1}"
NFS_ROOT="${NFS_ROOT:?Please set NFS_ROOT=/path/to/nfs/exp}"
LOCAL_SSD="${LOCAL_SSD:?Please set LOCAL_SSD=/path/to/local/nvme}"
MANIFEST="${MANIFEST:-${NFS_ROOT}/manifest/jobs.jsonl}"
MAX_WAVE="${MAX_WAVE:-6}"
RUNNER_MODULE="${RUNNER_MODULE:-source.entrypoints.run}"
GPUS="${GPUS:-0 1 2 3 4 5 6 7}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "${LOCAL_SSD}/logs" "${LOCAL_SSD}/checkpoints" "${LOCAL_SSD}/jax_cache"

if [ ! -f "${MANIFEST}" ]; then
    echo "[Node ${NODE_ID}] Generating manifest at ${MANIFEST}..."
    "${PYTHON}" "${SCRIPT_DIR}/generate_jobs.py" --output "${MANIFEST}"
fi

EXTRA_ARGS=()
if [ "${DRY_RUN}" = "1" ]; then
    EXTRA_ARGS+=(--dry-run)
fi

PIDS=()
for gpu in ${GPUS}; do
    echo "[Node ${NODE_ID}] Starting worker on GPU ${gpu}..."
    "${PYTHON}" "${SCRIPT_DIR}/worker.py" \
        --manifest "${MANIFEST}" \
        --nfs-root "${NFS_ROOT}" \
        --local-ssd "${LOCAL_SSD}" \
        --node-id "${NODE_ID}" \
        --gpu-id "${gpu}" \
        --max-wave "${MAX_WAVE}" \
        --runner-module "${RUNNER_MODULE}" \
        "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}" \
        > "${LOCAL_SSD}/logs/worker_node${NODE_ID}_gpu${gpu}.log" 2>&1 &
    PIDS+=($!)
    # Stagger startup by 2s so first worker populates local XLA cache cleanly.
    sleep 2
done

echo "[Node ${NODE_ID}] Launched ${#PIDS[@]} workers. Monitor with:"
echo "  ${PYTHON} ${SCRIPT_DIR}/status.py --nfs-root ${NFS_ROOT}"

FAIL=0
for pid in "${PIDS[@]}"; do
    wait "${pid}" || FAIL=1
done
exit "${FAIL}"
