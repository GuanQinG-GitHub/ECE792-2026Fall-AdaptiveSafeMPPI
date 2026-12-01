#!/bin/bash
# Stage 4 step 9: density sweep (minimum gap 0.6 / 0.5 / 0.4 / 0.3 / 0.2 m), 3 tasks x 4 variants each = 60 runs
cd /home/indro/Xinlei/AdaptiveSafeMPPI/SimValidation
PY=~/Xinlei/venvs/asmppi/bin/python
M="--filter lrsf --threshold 0.08 --thicken online --tag _m"
for g in 06 05 04 03 02; do
  W="--world worlds/forest_gap${g}_seed0.json --out step9/gap${g} --tasks 0,1,2 --log-every 10 --log-samples 16 --log-full"
  echo "=== gap ${g} $(date +%H:%M)"
  $PY scripts/s4_runs.py --controller log_mppi --disturbance none $W
  $PY scripts/s4_runs.py --controller log_mppi --disturbance worst_case $W
  $PY scripts/s4_runs.py --controller nominal --disturbance worst_case $W $M
  $PY scripts/s4_runs.py --controller log_mppi --disturbance worst_case $W $M
done
