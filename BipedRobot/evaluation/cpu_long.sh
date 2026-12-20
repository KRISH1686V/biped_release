#!/bin/bash
# 21 Nov 2026 (WORKING_RULES 21 Nov, LONG): 60-s walks (3000 steps), 30 walks, u 0.5 and 0, --exact -> compare_long60/. CPU, at most 3 at once.
V=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python3}; O=$V/compare_long60; mkdir -p $O/logs
J=()
for s in 11 12 13; do J+=("deploylong7mr17wLV $s |"); J+=("deploylong7mc17epLV $s _a500| --episode_allowance 500"); J+=("deploylong7mc17epLV $s _a3000| --episode_allowance 3000"); J+=("deploylong7mr17w $s |"); J+=("deploylong7mc17ep $s _a500| --episode_allowance 500"); done
for j in "${J[@]}"; do head=${j%%|*}; extra=${j#*|}; set -- $head; arm=$1; s=$2; tag=${3:-}
  [ -f $O/${arm}_s$s$tag.json ] && continue
  while [ $(ls $O/*.running 2>/dev/null | wc -l) -ge 3 ]; do sleep 30; done
  touch $O/${arm}_s$s$tag.running
  (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py $arm $s --walks 30 --seed0 10000 --steps 3000 --outdir compare_long60 --tag "$tag" --exact --u 0.5,0.5,0.5 0,0,0 $extra > $O/logs/${arm}_s$s$tag.log 2>&1; rm -f $O/${arm}_s$s$tag.running; echo "done $arm s$s$tag $(date '+%d %b %H:%M')") &
  sleep 5
done
wait; echo "LONG DONE $(date '+%d %b %H:%M')"
