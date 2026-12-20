#!/bin/bash
# 25 Nov 2026 (WORKING_RULES 24 Nov, R23): r17whL (21.6M) seeds 16-20, primary protocol, as primary_eval16.sh -> compare_primary/
# 22 Nov 2026 (WORKING_RULES 22 Nov, R20): r17whL and r17wcatL (21.6M), seeds 11-15, primary protocol (grid, robot-like line, switch, --exact, --load) -> compare_primary/
# 19 Nov 2026 (WORKING_RULES 19 Nov, SAUTE): c17sauteLV seeds 11-15, primary protocol (grid, robot-like line, switch, --exact, --load) -> compare_primary/.
V=$(cd "$(dirname "$0")" && pwd); R=$(cd "$(dirname "$0")/.." && pwd); PY=${PY:-python3}
O=$V/compare_primary; mkdir -p $O/logs
UB="1,1,1 0.75,0.75,0.75 0.5,0.5,0.5 0.25,0.25,0.25 0,0,0 0.25,1,1 0,1,1 1,0.25,1 1,0,1 1,1,0.25 1,1,0"
J=""; for s in 16 17 18 19 20; do J="$J deploylong21mr17wh:$s"; done
jobs() { ls $V/compare_primary/*.running $V/compare_r18b/*.running 2>/dev/null | wc -l; }
while true; do
  left=0
  for x in $J; do a=${x%%:*}; s=${x##*:}
    [ -f $O/${a}_s$s.json ] && continue; left=$((left+1)); [ -f $O/${a}_s$s.running ] && continue
    [ -f $R/checkpoints/fast_${a}_20261102_seed$s/seed_$s/sb3_her_final.pt ] || continue
    [ -f $R/runs/fast_${a}_20261102_seed$s/seed_$s/resolved_config.yaml ] || continue
    [ $(jobs) -ge 3 ] && continue
    touch $O/${a}_s$s.running
    (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py $a $s --walks 100 --seed0 10000 --outdir compare_primary --exact --load --u $UB --robot --robot_u 1,1,1 0.5,0.5,0.5 0,0,0 --switch "1,1,1>0,0,0" "0,0,0>1,1,1" > $O/logs/${a}_s$s.log 2>&1; rm -f $O/${a}_s$s.running; echo "done $a s$s $(date '+%d %b %H:%M')") &
    sleep 5
  done
  [ $left -eq 0 ] && { wait; echo "ALL EVAL18 (R23) DONE $(date '+%d %b %H:%M')"; exit 0; }
  sleep 300
done
