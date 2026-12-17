#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${PY:=python}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
slot="$1";shift
uuid=$(nvidia-smi -i "$slot" --query-gpu=uuid --format=csv,noheader)
used=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)
util=$(nvidia-smi -i "$uuid" --query-gpu=utilization.gpu --format=csv,noheader,nounits)
processes=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
if [[ "$used" -ge 60 || "$util" -ne 0 ]] || grep -Fxq "$uuid" <<< "$processes";then echo 'GPU busy';exit 9;fi
echo "free GPU $slot, used $used MiB, util $util"
CUDA_VISIBLE_DEVICES="$uuid" "$PY" -u train.py "$@"
