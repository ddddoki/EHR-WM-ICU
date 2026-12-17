#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
py=${PY:-python}
gpu="$1";shift
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
free_gpu() {
    local procs mem util
    procs=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
    if grep -Fxq "$uuid" <<< "$procs"; then return 1; fi
    mem=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)
    util=$(nvidia-smi -i "$uuid" --query-gpu=utilization.gpu --format=csv,noheader,nounits)
    [[ "$mem" -lt 60 && "$util" -eq 0 ]]
}
for seed in "$@"; do
    free_gpu || { echo "busy $gpu"; exit 9; }
    mkdir "outputs/run$seed"
    CUDA_VISIBLE_DEVICES=$uuid "$py" -u train.py "$seed" > "outputs/log$seed" 2>&1
    echo "done $seed"
    sleep 2
done
