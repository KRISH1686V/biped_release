#!/bin/bash
# 18 Nov 18:06 (WORKING_RULES 18 Nov, same time): evaluations for the arms of round 4 not in primary_eval9.sh. Primary protocol, --exact.
# r18c 11-13 and r18b 14-15 -> compare_r18b/ (grid + robot-like + switch); r17wLV, c17epLV 11-13 and r17wW50, r17wW200 11-13 -> compare_primary/ (grid + robot-like + switch).
V=$(cd "$(dirname "$0")" && pwd); R=$(cd "$(dirname "$0")/.." && pwd); PY=${PY:-python3}
UB="1,1,1 0.75,0.75,0.75 0.5,0.5,0.5 0.25,0.25,0.25 0,0,0 0.25,1,1 0,1,1 1,0.25,1 1,0,1 1,1,0.25 1,1,0"
J="compare_r18b:deploylong7mr18c:11 compare_r18b:deploylong7mr18c:12 compare_r18b:deploylong7mr18c:13 compare_r18b:deploylong7mr18b:14 compare_r18b:deploylong7mr18b:15"
for s in 11 12 13; do J="$J compare_primary:deploylong7mr17wLV:$s compare_primary:deploylong7mc17epLV:$s compare_primary:deploylong7mr17wW50:$s compare_primary:deploylong7mr17wW200:$s"; done
jobs() { ls $V/compare_primary/*.running $V/compare_r18b/*.running 2>/dev/null | wc -l; }
while true; do
  left=0
  for x in $J; do IFS=: read od a s <<< "$x"; O=$V/$od; mkdir -p $O/logs
    [ -f $O/${a}_s$s.json ] && continue; left=$((left+1)); [ -f $O/${a}_s$s.running ] && continue
    [ -f $R/checkpoints/fast_${a}_20261102_seed$s/seed_$s/sb3_her_final.pt ] || continue
    [ -f $R/runs/fast_${a}_20261102_seed$s/seed_$s/resolved_config.yaml ] || continue
    [ $(jobs) -ge 3 ] && continue
    touch $O/${a}_s$s.running
    (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py $a $s --walks 100 --seed0 10000 --outdir $od --exact --load --u $UB --robot --robot_u 1,1,1 0.5,0.5,0.5 0,0,0 --switch "1,1,1>0,0,0" "0,0,0>1,1,1" > $O/logs/${a}_s$s.log 2>&1; rm -f $O/${a}_s$s.running; echo "done $od $a s$s $(date '+%d %b %H:%M')") &
    sleep 5
  done
  [ $left -eq 0 ] && { wait; echo "ALL EVAL10 DONE $(date '+%d %b %H:%M')"; exit 0; }
  sleep 300
done
