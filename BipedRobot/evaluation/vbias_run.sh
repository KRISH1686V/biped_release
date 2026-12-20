#!/bin/bash
# 17 Nov 20:50: value_bias.py on r17w seeds 11-20, 20 walks, u 1, 0.5, 0 (WORKING_RULES 17 Nov, same time). Starts after cpu_round4.sh. CPU only, 3 at once.
V=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python3}; mkdir -p $V/compare_vbias/logs
sleep 60; while pgrep -f "cpu_round4.sh|exact_eval.sh|switch_traces.sh" > /dev/null; do sleep 120; done
for s in 11 12 13 14 15 16 17 18 19 20; do
  while [ $(pgrep -fc "value_bias.py deploylong7mr17w") -ge 3 ]; do sleep 30; done
  (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/value_bias.py deploylong7mr17w $s 20 1,1,1 0.5,0.5,0.5 0,0,0 > $V/compare_vbias/logs/r17w_s$s.log 2>&1; echo "done s$s $(date '+%d %b %H:%M')") &
  sleep 5
done
wait; echo "VBIAS DONE $(date '+%d %b %H:%M')"
