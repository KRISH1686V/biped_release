#!/bin/bash
# 18 Nov 2026 (WORKING_RULES 18 Nov): push robustness on the primary protocol with pushes on (compare_eval.py --push: the arm's training pushes, 3 N every 125 steps),
# 100 walks, test seeds 10000-10099. Output compare_push/. Starts after cpu_load.sh. CPU, at most 4 at once.
V=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python3}; O=$V/compare_push; mkdir -p $O/logs
while pgrep -f cpu_load.sh > /dev/null; do sleep 120; done
J=()
for s in 11 12 13 14 15 16 17 18 19 20; do J+=("deploylong7mr17w $s | --u 1,1,1 0.5,0.5,0.5 0,0,0"); J+=("deploylong7mc17lagK $s | --u 1,1,1 0.5,0.5,0.5 0,0,0"); J+=("deploylong7mc17wc $s | --u 1,1,1 0.5,0.5,0.5 0,0,0"); J+=("deploylong7mc17plain $s | --u 1,1,1"); J+=("deploylong7mc17lagBmid $s | --u 1,1,1"); done
for s in 11 12 13 14 15; do J+=("deploylong7mc17lagCtight $s | --u 1,1,1"); J+=("deploylong7mc17lagCmin $s | --u 1,1,1"); J+=("deploylong7mc17ep $s | --u 1,1,1 0.5,0.5,0.5 0,0,0"); done
for j in "${J[@]}"; do head=${j%%|*}; args=${j#*|}; set -- $head; arm=$1; s=$2
  [ -f $O/${arm}_s$s.json ] && continue
  [ -f $(cd "$(dirname "$0")/.." && pwd)/checkpoints/fast_${arm}_20261102_seed$s/seed_$s/sb3_her_final.pt ] || continue
  while [ $(ls $O/*.running 2>/dev/null | wc -l) -ge 4 ]; do sleep 30; done
  touch $O/${arm}_s$s.running
  (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py $arm $s --walks 100 --seed0 10000 --outdir compare_push --push $args > $O/logs/${arm}_s$s.log 2>&1; rm -f $O/${arm}_s$s.running; echo "done $arm s$s $(date '+%d %b %H:%M')") &
  sleep 2; done
wait; echo "PUSH DONE $(date '+%d %b %H:%M')"
