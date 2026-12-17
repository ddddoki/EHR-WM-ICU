#!/usr/bin/env bash
# Wait for each full frozen state cache, then check the allocated device immediately before training.
set -euo pipefail
umask 077
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
: "${PY:=python}"
: "${SLOT:=1}"
for s in "$@"; do
    while [[ ! -e "private/cache${s}.npz" ]]; do sleep 5; done
    sleep 1
    gpu=""
    export CUDA_VISIBLE_DEVICES=""
    if command -v nvidia-smi >/dev/null; then
        uuid=$(nvidia-smi -i "$SLOT" --query-gpu=uuid --format=csv,noheader)
        used=$(nvidia-smi -i "$SLOT" --query-gpu=memory.used --format=csv,noheader,nounits)
        util=$(nvidia-smi -i "$SLOT" --query-gpu=utilization.gpu --format=csv,noheader,nounits)
        procs=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
        if [[ "$used" -lt 60 && "$util" -eq 0 ]] && ! grep -Fxq "$uuid" <<< "$procs";then
            export CUDA_VISIBLE_DEVICES="$uuid"
            gpu="--gpu"
        fi
    fi
    if [[ ! -e "private/paths${s}.npz" ]];then
        "$PY" -u calibrate.py --private private --seed "$s" $gpu > "head${s}.log" 2>&1
    fi
    CUDA_VISIBLE_DEVICES="" "$PY" -u stress.py --private private --seed "$s"
done
