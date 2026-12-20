#!/bin/bash
# 18 Nov 20:22 (WORKING_RULES 18 Nov, same time): CaT specialists c17catmid / c17cattight / c17catmin, seeds 11-15, evaluated as the other specialists
# (primary protocol, --u 1,1,1 --robot, --exact at r17's rates, --load) -> compare_primary/, as each run finishes. At most 3 evaluations at once across folders.
V=$(cd "$(dirname "$0")" && pwd); R=$(cd "$(dirname "$0")/.." && pwd); PY=${PY:-python3}
O=$V/compare_primary; mkdir -p $O/logs
J=""; for s in 11 12 13 14 15; do for n in catmid cattight catmin; do J="$J deploylong7mc17$n:$s"; done; done
jobs() { ls $V/compare_primary/*.running $V/compare_r18b/*.running 2>/dev/null | wc -l; }
while true; do
  left=0
  for x in $J; do a=${x%%:*}; s=${x##*:}
    [ -f $O/${a}_s$s.json ] && continue; left=$((left+1)); [ -f $O/${a}_s$s.running ] && continue
    [ -f $R/checkpoints/fast_${a}_20261102_seed$s/seed_$s/sb3_her_final.pt ] || continue
    [ -f $R/runs/fast_${a}_20261102_seed$s/seed_$s/resolved_config.yaml ] || continue
    [ $(jobs) -ge 3 ] && continue
    touch $O/${a}_s$s.running
    (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py $a $s --walks 100 --seed0 10000 --outdir compare_primary --exact --load --u 1,1,1 --robot > $O/logs/${a}_s$s.log 2>&1; rm -f $O/${a}_s$s.running; echo "done $a s$s $(date '+%d %b %H:%M')") &
    sleep 5
  done
  [ $left -eq 0 ] && { wait; echo "ALL EVAL11 (CaT) DONE $(date '+%d %b %H:%M')"; exit 0; }
  sleep 300
done
