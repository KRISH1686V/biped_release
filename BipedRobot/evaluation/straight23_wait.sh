#!/bin/bash
# 25 Nov 2026: straight_check.py (60-s walks) for each ROUND 23 seed once its training has ended, so ROUND 22-24 seeds are compared on the same check.
cd "$(dirname "$0")"
PY=${PY:-python3}; R=$(cd "$(dirname "$0")/.." && pwd)
left="r18bGcaps:11 r18cGcaps:11 r18bGcaps:12 r18cGcaps:12 r18bGcaps:13 r18cGcaps:13"
while [ -n "$left" ]; do
  next=""
  for x in $left; do
    a=${x%%:*}; s=${x##*:}; N=fast_deploylong7m${a}_20261102_seed$s
    if [ -f $R/checkpoints/$N/seed_$s/sb3_her_final.pt ] && ! pgrep -f "exp_name $N" > /dev/null; then
      ( CUDA_VISIBLE_DEVICES="" nice -n 15 $PY straight_check.py $a $s > straight/logs/${a}_s$s.log 2>&1; echo "done $a s$s $(date '+%d %b %H:%M')" ) &
    else
      next="$next $x"
    fi
  done
  left=$(echo $next)
  [ -n "$left" ] && sleep 300
done
wait
echo "ALL ROUND 23 STRAIGHT CHECKS DONE $(date '+%d %b %H:%M')"
