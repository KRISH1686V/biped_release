#!/bin/bash
# 15 Nov 2026: screening (test seeds 9800-9819, 20 walks, same flags as compare_all.sh) for the comparison arms that compare_all.sh never reached:
# the tuned Lagrangian (c17lagB*), fixed penalties 0.1 and 1.0, c17pen03 s15, the episode budget c17ep, and c17L3b s11 (tuning run, same config and seed
# as c17lagCmin s11). Reporting only: every choice for these arms is already fixed. Two at a time, CPU only, below training in priority.
V=$(cd "$(dirname "$0")" && pwd); R=$(cd "$(dirname "$0")/.." && pwd); PY=${PY:-python3}
LIST="deploylong7mc17L3b:11 deploylong7mc17lagBtight:11 deploylong7mc17lagBtight:14 deploylong7mc17lagBmin:11 deploylong7mc17lagBmin:13 deploylong7mc17lagBmin:14 deploylong7mc17pen03:15"
for s in 11 12 13 14 15 16 17 18 19 20; do LIST="$LIST deploylong7mc17lagBmid:$s"; done
for a in deploylong7mc17pen01 deploylong7mc17pen10 deploylong7mc17ep; do for s in 11 12 13 14 15; do LIST="$LIST $a:$s"; done; done
cd $(cd "$(dirname "$0")/../.." && pwd)
for x in $LIST; do a=${x%%:*}; s=${x##*:}; D=$R/checkpoints/fast_${a}_20261102_seed$s/seed_$s
  [ -f $V/compare/${a}_s$s.json ] && continue
  [ -f $D/sb3_her_final.pt ] || { echo "no checkpoint $a s$s"; continue; }
  while [ $(ls $V/compare/*.running 2>/dev/null | wc -l) -ge 2 ]; do sleep 20; done
  touch $V/compare/${a}_s$s.running
  case $a in *r17w*|*c17ep*) EX="--u 1,1,1 0.875,0.875,0.875 0.75,0.75,0.75 0.625,0.625,0.625 0.5,0.5,0.5 0.375,0.375,0.375 0.25,0.25,0.25 0.125,0.125,0.125 0,0,0 --robot_u 1,1,1 0.5,0.5,0.5 0,0,0 --switch 1,1,1>0,0,0 0,0,0>1,1,1";; *) EX="--u 1,1,1";; esac
  (CUDA_VISIBLE_DEVICES="" nice -n 10 $PY $V/compare_eval.py $a $s $EX --robot > $V/compare/${a}_s$s.log 2>&1; rm -f $V/compare/${a}_s$s.running; echo "done $a s$s $(date '+%d %b %H:%M')") &
  sleep 5
done
wait; echo "all done $(date '+%d %b %H:%M')"
