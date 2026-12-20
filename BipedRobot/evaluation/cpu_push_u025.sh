#!/bin/bash
# 18 Nov 20:25 (WORKING_RULES 18 Nov, same time): r17w at u 0.25 with pushes (the setting of c17lagCtight), seeds 11-20, as cpu_push.sh. CPU, at most 3 at once.
V=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python3}; O=$V/compare_push; mkdir -p $O/logs
for s in 11 12 13 14 15 16 17 18 19 20; do arm=deploylong7mr17w
  [ -f $O/${arm}_s${s}_u025.json ] && continue
  while [ $(ls $O/*.running 2>/dev/null | wc -l) -ge 3 ]; do sleep 30; done
  touch $O/${arm}_s${s}_u025.running
  (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py $arm $s --walks 100 --seed0 10000 --outdir compare_push --tag _u025 --push --u 0.25,0.25,0.25 > $O/logs/${arm}_s${s}_u025.log 2>&1; rm -f $O/${arm}_s${s}_u025.running; echo "done $arm s$s u025 $(date '+%d %b %H:%M')") &
  sleep 5
done
wait; echo "PUSH U025 DONE $(date '+%d %b %H:%M')"
