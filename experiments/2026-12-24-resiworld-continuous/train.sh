#!/bin/bash
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
read i j < <("$1" -c "import os;print(*sorted(os.sched_getaffinity(0))[:2])")
py=$1
shift
run(){
  local core=$1 job=$2 arg=$3
  exec 8>"private/worker$core.lock"
  flock 8
  export CUDA_VISIBLE_DEVICES=""
  for id in 5 7 3 4 0 1 2 6;do
    exec 9>private/card"$id".lock
    flock -n 9 || continue
    good=1
    for i in 1 2; do
      read -r uuid mem util < <(nvidia-smi -i "$id" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits|tr -d ',')
      procs=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
      if [[ $mem -ge 250 || $util -ne 0 ]] || grep -Fxq "$uuid" <<<"$procs";then good=0;break;fi
      if [ "$i" = 1 ];then sleep 2;fi
    done
    if [ "$good" = 1 ];then
      export CUDA_VISIBLE_DEVICES=$uuid
      break
    fi
    flock -u 9
  done
  echo "$(date -Is) $job $arg GPU=$CUDA_VISIBLE_DEVICES core=$core"
  taskset -c "$core" "$py" -u "$job.py" "$arg"
  echo "DONE $job $arg $(date -Is)"
}
worker(){
   local core=$1 k=$2 seed arm
   for seed in 1203 1204 1205; do
     for arm in C F D E A0 A1 A2 A3 B01 B02 B03 B12 B13 B23; do
       k=$((k+1))
       if [ $((k%2)) -ne 1 ];then continue;fi
       local key="${seed}_${arm}"
       if [ -s "private/model_$key.pt" ];then continue;fi
       ( run "$core" model "$key" ) > "logs/$key.log" 2>&1
     done
   done
}
worker "$i" 0 & w1=$!
worker "$j" 1 & w2=$!
ec=0;wait "$w1" || ec=1; wait "$w2" || ec=1
exit $ec
