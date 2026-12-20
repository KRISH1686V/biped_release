#!/bin/bash
# ROUND 29 (WORKING_RULES 28 Nov 18:27): evaluate each anchored fine-tuning seed (r18bGRcapsftA2, A10) as soon as its training ends: gait_check (S1-S3), gait_limits, heading_eval (H1, H3, H4),
# robotline check, compare_eval harsh line (H5), dial_robust_eval (strict line), robot_setting_check (S4), heading_estimate_eval true heading (read). CPU only.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
PY=${PY:-python3}; R=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p heading/logs compare_r18bH/logs gaitcheck gaitlim dial/logs robotset hest/logs
left="r18bGRcapsftA2:11 r18bGRcapsftA10:11 r18bGRcapsftA2:12 r18bGRcapsftA10:12 r18bGRcapsftA2:13 r18bGRcapsftA10:13"
while [ -n "$left" ]; do
  next=""
  for x in $left; do
    a=${x%%:*}; s=${x##*:}; N=fast_deploylong7m${a}_20261102_seed$s
    if [ -f $R/checkpoints/$N/seed_$s/sb3_her_final.pt ] && ! pgrep -f "exp_name $N" > /dev/null; then
      echo "evaluating $a s$s $(date '+%d %b %H:%M')"
      ( nice -n 15 $PY gait_check.py $a $s robot > gaitcheck/${a}_s${s}_robot.log 2>&1 &
        nice -n 15 $PY heading_eval.py $a $s > heading/logs/${a}_s$s.log 2>&1 &
        nice -n 15 $PY robotline_switch.py check $a $s > compare_r18bH/logs/check_${a}_s$s.json 2> compare_r18bH/logs/check_${a}_s$s.err &
        (cd $(cd "$(dirname "$0")/../.." && pwd); nice -n 15 $PY $(pwd)/BipedRobot/evaluation/compare_eval.py deploylong7m$a $s --walks 100 --seed0 10000 --outdir compare_r18b --exact --load --u 1,1,1 0.75,0.75,0.75 0.5,0.5,0.5 0.25,0.25,0.25 0,0,0 0.25,1,1 0,1,1 1,0.25,1 1,0,1 1,1,0.25 1,1,0 --robot --robot_u 1,1,1 0.5,0.5,0.5 0,0,0 --switch "1,1,1>0,0,0" "0,0,0>1,1,1" > BipedRobot/evaluation/compare_r18bH/logs/eval_${a}_s$s.log 2>&1) &
        (cd $(cd "$(dirname "$0")/../.." && pwd); nice -n 15 $PY BipedRobot/evaluation/gait_limits.py $a:$s > BipedRobot/evaluation/gaitlim/${a}_s$s.txt 2>&1) &
        nice -n 15 $PY dial_robust_eval.py $a $s > dial/logs/${a}_s$s.log 2>&1 &
        nice -n 15 $PY robot_setting_check.py $a $s > robotset/${a}_s$s.log 2>&1 &
        nice -n 15 $PY heading_estimate_eval.py $a $s true 9800 60 robot 0 > hest/logs/${a}_s${s}_true.log 2>&1 &
        wait; echo "done $a s$s $(date '+%d %b %H:%M')" ) &
    else
      next="$next $x"
    fi
  done
  left=$(echo $next)
  [ -n "$left" ] && sleep 300
done
wait
echo "ALL ROUND 29 EVALUATIONS DONE $(date '+%d %b %H:%M')"
