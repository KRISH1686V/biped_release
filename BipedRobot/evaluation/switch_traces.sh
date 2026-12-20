#!/bin/bash
# 17 Nov 20:14: traces for the switch figure (fig:switch): r17w seeds 11-20, switch at step 250 in both directions, 20 walks on test seeds 10000-10019,
# compare_eval.py --traces, output compare_traces/. Starts when exact_eval.sh has ended. CPU only, 3 at once.
V=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python3}; O=$V/compare_traces; mkdir -p $O/logs
while pgrep -f exact_eval.sh > /dev/null; do sleep 120; done
for s in 11 12 13 14 15 16 17 18 19 20; do
  while [ $(pgrep -fc "outdir compare_traces") -ge 3 ]; do sleep 30; done
  (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py deploylong7mr17w $s --u 1,1,1 --walks 20 --seed0 10000 --outdir compare_traces --switch "1,1,1>0,0,0" "0,0,0>1,1,1" --traces > $O/logs/r17w_s$s.log 2>&1; echo "done s$s $(date '+%d %b %H:%M')") &
  sleep 5
done
wait; echo "TRACES DONE $(date '+%d %b %H:%M')"
