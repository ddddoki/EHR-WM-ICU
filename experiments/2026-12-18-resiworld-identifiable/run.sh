#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${PY:=python}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p private
exec 8>private/run.lock
flock -n 8 || exit 8
test ! -f private/complete || exit 0
echo "started $(date -u)"
"$PY" -u train.py --smoke --cpu 1203
gpu=
if command -v nvidia-smi >/dev/null 2>&1; then
    active=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
    while IFS=, read -r id uuid mem util; do
        uuid="${uuid// /}"
        echo "GPU $id mem $mem util $util"
        if [[ "$mem" -lt 60 && "$util" -eq 0 ]] && ! grep -Fxq "$uuid" <<< "$active"; then
            gpu=$uuid; break
        fi
    done < <(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
fi
if [[ -n "$gpu" ]];then
    echo "Idle GPU $id"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u train.py 1203 1204 1205
else
    echo 'No empty GPU. Running two CPU threads.'
    "$PY" -u train.py --cpu 1203 1204 1205
fi
touch private/complete
bash evaluate.sh
