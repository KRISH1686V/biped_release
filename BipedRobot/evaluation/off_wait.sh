#!/bin/bash
# (OFF, WORKING_RULES 30 Nov) evaluate each budgets-off policy as soon as its training ends. CPU only. Stage 1: strict line + gait limits;
# stage 2: strict line, gait limits, gait check, true-heading 60-s walks (offset fit). Read at u 1 only (the budget these policies trained at).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
PY=${PY:-python3}; R=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p dial/logs gaitlim gaitcheck hest/logs
left="r18bGcapsOFF:11 r18bGcapsOFF:12 r18bGcapsOFF:13 r18bGcapsOFF:14 r18bGcapsOFF:15 r18bGRcapsftA2W90OFF:11 r18bGRcapsftA2W90OFF:12 r18bGRcapsftA2W90OFF:13 r18bGRcapsftA2W90OFF:14 r18bGRcapsftA2W90OFF:15"
while [ -n "$left" ]; do
  next=""
  for x in $left; do
    a=${x%%:*}; s=${x##*:}; N=fast_deploylong7m${a}_20261102_seed$s
    if [ -f $R/checkpoints/$N/seed_$s/sb3_her_final.pt ] && ! pgrep -f "exp_name $N " > /dev/null; then
      echo "evaluating $a s$s $(date '+%d %b %H:%M')"
      ( nice -n 15 $PY dial_robust_eval.py $a $s > dial/logs/${a}_s$s.log 2>&1 &
        (cd $(cd "$(dirname "$0")/../.." && pwd); nice -n 15 $PY BipedRobot/evaluation/gait_limits.py $a:$s > BipedRobot/evaluation/gaitlim/${a}_s$s.txt 2>&1) &
        if [[ $a == *capsft* ]]; then
          nice -n 15 $PY gait_check.py $a $s robot > gaitcheck/${a}_s${s}_robot.log 2>&1 &
          nice -n 15 $PY heading_estimate_eval.py $a $s true 9800 60 robot 0 > hest/logs/${a}_s${s}_true.log 2>&1 &
        fi
        wait; echo "done $a s$s $(date '+%d %b %H:%M')" ) &
    else
      next="$next $x"
    fi
  done
  left=$(echo $next)
  [ -n "$left" ] && sleep 300
done
wait
echo "ALL OFF EVALUATIONS DONE $(date '+%d %b %H:%M')"
