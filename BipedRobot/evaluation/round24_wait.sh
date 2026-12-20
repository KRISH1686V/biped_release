#!/bin/bash
# ROUND 24 (WORKING_RULES 25 Nov 2026): evaluate each r18bGL / r18cGLcaps seed (also with straight_check.py) as soon as its training ends, as heading_wait.sh did for ROUND 21. CPU only.
cd "$(dirname "$0")"
PY=${PY:-python3}; R=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p heading/logs compare_r18bH/logs
left="r18bGL:11 r18cGLcaps:11 r18bGL:12 r18cGLcaps:12 r18bGL:13 r18cGLcaps:13"
while [ -n "$left" ]; do
  next=""
  for x in $left; do
    a=${x%%:*}; s=${x##*:}; N=fast_deploylong7m${a}_20261102_seed$s
    if [ -f $R/checkpoints/$N/seed_$s/sb3_her_final.pt ] && ! pgrep -f "exp_name $N" > /dev/null; then
      echo "evaluating $a s$s $(date '+%d %b %H:%M')"
      ( CUDA_VISIBLE_DEVICES="" nice -n 15 $PY heading_eval.py $a $s > heading/logs/${a}_s$s.log 2>&1
        CUDA_VISIBLE_DEVICES="" nice -n 15 $PY straight_check.py $a $s > straight/logs/${a}_s$s.log 2>&1
        CUDA_VISIBLE_DEVICES="" nice -n 15 $PY robotline_switch.py check $a $s > compare_r18bH/logs/check_${a}_s$s.json 2> compare_r18bH/logs/check_${a}_s$s.err
        (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $(pwd)/BipedRobot/evaluation/compare_eval.py deploylong7m$a $s --walks 100 --seed0 10000 --outdir compare_r18b --exact --load --u 1,1,1 0.75,0.75,0.75 0.5,0.5,0.5 0.25,0.25,0.25 0,0,0 0.25,1,1 0,1,1 1,0.25,1 1,0,1 1,1,0.25 1,1,0 --robot --robot_u 1,1,1 0.5,0.5,0.5 0,0,0 --switch "1,1,1>0,0,0" "0,0,0>1,1,1" > BipedRobot/evaluation/compare_r18bH/logs/eval_${a}_s$s.log 2>&1)
        echo "done $a s$s $(date '+%d %b %H:%M')" ) &
    else
      next="$next $x"
    fi
  done
  left=$(echo $next)
  [ -n "$left" ] && sleep 300
done
wait
echo "ALL ROUND 24 EVALUATIONS DONE $(date '+%d %b %H:%M')"
