#!/bin/bash
# Stage 4 step 3: all forest runs (collision radius 0.25 m; LRSF threshold +0.005 m; extra variant +0.05 m)
cd /home/indro/Xinlei/AdaptiveSafeMPPI/SimValidation
PY=~/Xinlei/venvs/asmppi/bin/python
O="--out step3 --log-every 10 --log-samples 16"
for d in none worst_case; do
  for c in log_mppi nominal; do
    $PY scripts/s4_runs.py --controller $c --disturbance $d $O
    $PY scripts/s4_runs.py --controller $c --disturbance $d --filter lrsf $O
  done
done
for d in none worst_case; do
  for c in log_mppi nominal; do
    $PY scripts/s4_runs.py --controller $c --disturbance $d --filter lrsf --threshold 0.05 --tag _eps05 $O
  done
done
