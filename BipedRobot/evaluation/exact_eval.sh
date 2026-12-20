#!/bin/bash
# 17 Nov 20:04: exact budget checks (compare_eval.py --exact) for every arm of the comparison, on the primary protocol (100 episodes, test seeds 10000-10099,
# deterministic, 0.1 m/s unless a command is given), CPU only, at most 5 at once. Also r17w at the ceiling-matched budgets (2 r(u') = r(u) for u 0.25 and 0;
# jshake clipped at u_low -0.3 for u 0) and at commands 0.08 and 0.12. Output compare_exact/. WORKING_RULES 17 Nov, same time.
V=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python3}; O=$V/compare_exact; mkdir -p $O/logs
DIAG="1,1,1 0.75,0.75,0.75 0.5,0.5,0.5 0.25,0.25,0.25 0,0,0"
J=()
for s in 11 12 13 14 15 16 17 18 19 20; do J+=("deploylong7mr17w $s | --u $DIAG"); done
for s in 11 12 13 14 15; do J+=("deploylong7mc17ep $s | --u $DIAG"); done
for a in c17lagBmid c17lagCtight c17lagCmin; do for s in 11 12 13 14 15; do J+=("deploylong7m$a $s | --u 1,1,1"); done; done
for s in 11 12 13 14 15; do J+=("deploylong7mc17lagK $s | --u $DIAG"); J+=("deploylong7mc17wc $s | --u $DIAG"); done
for s in 11 12 13 14 15 16 17 18 19 20; do J+=("deploylong7mc17plain $s | --u 1,1,1"); done
for s in 11 12 13 14 15 16 17 18 19 20; do J+=("deploylong7mr17w $s _ceil | --u 0.0728,0.0347,-0.1369 -0.1772,-0.2153,-0.3"); done
for a in c17lagBtight c17lagBmin c17pen01 c17pen03 c17pen10 c17plainW; do for s in 11 12 13 14 15; do J+=("deploylong7m$a $s | --u 1,1,1"); done; done
for s in 11 12 13 14 15; do J+=("deploylong7mr17wNR $s | --u $DIAG"); J+=("deploylong7mr17wh $s | --u $DIAG"); J+=("deploylong21mr17wL $s | --u $DIAG"); done
for c in 0.08 0.12; do for s in 11 12 13 14 15 16 17 18 19 20; do J+=("deploylong7mr17w $s _cmd$c | --u 1,1,1 0.5,0.5,0.5 0,0,0 --command $c"); done; done
running() { ls $O/*.running 2>/dev/null | wc -l; }
for j in "${J[@]}"; do
  head=${j%%|*}; args=${j#*|}; set -- $head; arm=$1; s=$2; tag=${3:-}
  [ -f $O/${arm}_s$s$tag.json ] && continue
  [ -f $(cd "$(dirname "$0")/.." && pwd)/checkpoints/fast_${arm}_20261102_seed$s/seed_$s/sb3_her_final.pt ] || { echo "missing $arm s$s"; continue; }
  while [ $(running) -ge 5 ]; do sleep 30; done
  touch $O/${arm}_s$s$tag.running
  (cd $(cd "$(dirname "$0")/../.." && pwd); eval CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py $arm $s --walks 100 --seed0 10000 --outdir compare_exact --tag "'$tag'" --exact $args > $O/logs/${arm}_s$s$tag.log 2>&1; rm -f $O/${arm}_s$s$tag.running; echo "done $arm s$s$tag $(date '+%d %b %H:%M')") &
  sleep 2
done
wait; echo "ALL EXACT EVALUATIONS DONE $(date '+%d %b %H:%M')"
