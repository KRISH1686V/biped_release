#!/bin/bash
# ROUND 21 (WORKING_RULES 23 Nov 2026): evaluate each r18bH seed as soon as its training ends. CPU only. Per seed: heading_eval.py (aligned meshes,
# robot-like line, u 1 / 0.5 / 0 and the 1 -> 0 switch), robotline_switch.py check, and compare_eval.py with the same flags as the r18b candidates (primary_eval10.sh) into compare_r18b/.
cd "$(dirname "$0")"
PY=${PY:-python3}; R=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p heading/logs compare_r18bH/logs
left="11 12 13"
while [ -n "$left" ]; do
  next=""
  for s in $left; do
    N=fast_deploylong7mr18bH_20261102_seed$s
    if [ -f $R/checkpoints/$N/seed_$s/sb3_her_final.pt ] && ! pgrep -f "exp_name $N" > /dev/null; then
      echo "evaluating r18bH s$s $(date '+%d %b %H:%M')"
      ( CUDA_VISIBLE_DEVICES="" nice -n 15 $PY heading_eval.py r18bH $s > heading/logs/r18bH_s$s.log 2>&1
        CUDA_VISIBLE_DEVICES="" nice -n 15 $PY robotline_switch.py check r18bH $s > compare_r18bH/logs/check_s$s.json 2> compare_r18bH/logs/check_s$s.err
        (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $(pwd)/BipedRobot/evaluation/compare_eval.py deploylong7mr18bH $s --walks 100 --seed0 10000 --outdir compare_r18b --exact --load --u 1,1,1 0.75,0.75,0.75 0.5,0.5,0.5 0.25,0.25,0.25 0,0,0 0.25,1,1 0,1,1 1,0.25,1 1,0,1 1,1,0.25 1,1,0 --robot --robot_u 1,1,1 0.5,0.5,0.5 0,0,0 --switch "1,1,1>0,0,0" "0,0,0>1,1,1" > BipedRobot/evaluation/compare_r18bH/logs/eval_s$s.log 2>&1)
        echo "done r18bH s$s $(date '+%d %b %H:%M')" ) &
    else
      next="$next $s"
    fi
  done
  left=$(echo $next)
  [ -n "$left" ] && sleep 300
done
wait
echo "ALL ROUND 21 EVALUATIONS DONE $(date '+%d %b %H:%M')"
