#!/bin/bash
# Stage 4 step 8: full run set. 3 forests (minimum gap 0.75 m, seeds 0-2) x 5 tasks x 6 variants = 90 runs, full logging.
cd /home/indro/Xinlei/AdaptiveSafeMPPI/SimValidation
PY=~/Xinlei/venvs/asmppi/bin/python
M="--filter lrsf --threshold 0.08 --thicken online --tag _m"
for sd in 0 1 2; do
  W="--world worlds/forest_gap075_seed${sd}.json --out step8/seed${sd} --tasks 0,1,2,3,4 --log-every 10 --log-samples 16 --log-full"
  for c in nominal log_mppi; do
    $PY scripts/s4_runs.py --controller $c --disturbance none $W
    $PY scripts/s4_runs.py --controller $c --disturbance worst_case $W
    $PY scripts/s4_runs.py --controller $c --disturbance worst_case $W $M
  done
done
