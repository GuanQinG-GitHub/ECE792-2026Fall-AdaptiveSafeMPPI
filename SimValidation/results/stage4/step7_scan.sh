#!/bin/bash
# Stage 4 step 7: density scan (minimum gap 0.75 / 1.0 / 1.5 m), 3 tasks each
cd /home/indro/Xinlei/AdaptiveSafeMPPI/SimValidation
PY=~/Xinlei/venvs/asmppi/bin/python
M="--filter lrsf --threshold 0.08 --thicken online --tag _m"
for g in 15 10 075; do
  W="--world worlds/forest_gap${g}_seed0.json --out step7_gap${g} --tasks 0,1,2 --log-every 10 --log-samples 16"
  $PY scripts/s4_runs.py --controller nominal --disturbance none $W
  $PY scripts/s4_runs.py --controller nominal --disturbance worst_case $W
  $PY scripts/s4_runs.py --controller log_mppi --disturbance worst_case $W
  $PY scripts/s4_runs.py --controller log_mppi --disturbance worst_case $W $M
  $PY scripts/s4_runs.py --controller nominal --disturbance worst_case $W $M
done
