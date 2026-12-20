#!/bin/bash
# 18 Nov 2026 (WORKING_RULES 18 Nov): actuator load (compare_eval --load) on the primary protocol: r17w 11-20 at u 1, 0.5, 0; c17plainW 11-15 at commands 0.04-0.1;
# the specialists at their limits. Output compare_load/. CPU, at most 4 at once.
V=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python3}; O=$V/compare_load; mkdir -p $O/logs
J=()
for s in 11 12 13 14 15 16 17 18 19 20; do J+=("deploylong7mr17w $s | --u 1,1,1 0.5,0.5,0.5 0,0,0"); done
for c in 0.04 0.06 0.08 0.1; do for s in 11 12 13 14 15; do J+=("deploylong7mc17plainW $s _cmd$c | --u 1,1,1 --command $c"); done; done
for a in c17lagBmid c17lagCtight c17lagCmin; do for s in 11 12 13 14 15; do J+=("deploylong7m$a $s | --u 1,1,1"); done; done
for j in "${J[@]}"; do head=${j%%|*}; args=${j#*|}; set -- $head; arm=$1; s=$2; tag=${3:-}
  [ -f $O/${arm}_s$s$tag.json ] && continue
  while [ $(ls $O/*.running 2>/dev/null | wc -l) -ge 4 ]; do sleep 30; done
  touch $O/${arm}_s$s$tag.running
  (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py $arm $s --walks 100 --seed0 10000 --outdir compare_load --tag "$tag" --load $args > $O/logs/${arm}_s$s$tag.log 2>&1; rm -f $O/${arm}_s$s$tag.running; echo "done $arm s$s$tag $(date '+%d %b %H:%M')") &
  sleep 2; done
wait; echo "LOAD DONE $(date '+%d %b %H:%M')"
