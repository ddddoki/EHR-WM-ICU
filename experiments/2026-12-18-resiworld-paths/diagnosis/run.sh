#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
old=${1:-../../resiworld_replay_20261218/outputs}
new=${2:-../outputs}
py=${PY:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
a=$(mktemp -d)
b=$(mktemp -d)
"$py" shared.py "$old" "$new" "$a" --skip-tied --models joint replay aligned spec static &
pid=$!
"$py" posterior.py "$old" "$new" .
"$py" shared.py "$old" "$new" "$b" --skip-tied --models base time
wait "$pid"
cat "$a/bounds.csv" >bounds.csv
tail -n +2 "$b/bounds.csv" >>bounds.csv
cp "$a/paired.csv" paired.csv
rm "$a/bounds.csv" "$a/paired.csv" "$b/bounds.csv"
rmdir "$a" "$b"
