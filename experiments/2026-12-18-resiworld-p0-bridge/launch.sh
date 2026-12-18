#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
ids=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES=""
while IFS=',' read -r i uuid mem util; do
  uuid=${uuid// /}
  if (( mem<60 && util==0 )) && ! grep -Fqx "$uuid" <<< "$ids"; then export CUDA_VISIBLE_DEVICES="$i"; break; fi
done < <(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
echo "Selected ${CUDA_VISIBLE_DEVICES:-CPU}"
nice -n 8 "$PY" -B -u ablation/fix.py
