#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${PY:=python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
: "${REGISTRY:=$(find .. -maxdepth 2 -path '../csd_resilience_20261207.*/registry.json' -print -quit)}"
: "${FROZEN:=$(find .. -maxdepth 2 -path '../resiworld_replay_clinical_20261218.*/PRIVATE' -print -quit)}"
echo "Evaluating $(date -u)"
"$PY" -u metrics/score.py --private private --events ../resiworld_paths_20261218/clinical/private --evidence ../resiworld_evidence_20261218/private --frozen "$FROZEN" --registry "$REGISTRY" --output metrics
"$PY" -u risk/evaluate.py &
risk_id=$!
"$PY" -u bench/bench.py --frozen "$FROZEN"
wait "$risk_id"
echo "Scored $(date -u)"
touch private/evaluated
