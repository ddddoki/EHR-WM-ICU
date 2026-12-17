#!/usr/bin/env bash
# Uses an unoccupied GPU only. Otherwise use two CPU threads.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
py=${PY:-python}
for seed in "$@"; do
    until [[ -f "outputs/features${seed}_test.npz" ]];do sleep 4;done
    test ! -e "outputs/pred${seed}.npz"
    gpu=""
    for id in ${CANDIDATE_GPU_IDS:-3 4 2 0 5 6 7};do
        read -r uuid mem util < <(nvidia-smi -i "$id" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits|tr -d ',')
        if [[ "$mem" -lt 60 && "$util" -eq 0 ]]; then
            pids=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
            if ! grep -Fxq "$uuid" <<< "$pids";then gpu=$uuid;break;fi
        fi
    done
    echo "seed $seed device ${gpu:-cpu}"
    CUDA_VISIBLE_DEVICES="$gpu" nice -n 10 "$py" -u train.py "$seed"
done
