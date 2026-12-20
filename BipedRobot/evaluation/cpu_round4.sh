#!/bin/bash
# 17 Nov 20:39 (WORKING_RULES 17 Nov, same time): (1) replication on fresh test seeds 30000-30099 (never used before), --exact, main arms, output compare_fresh/;
# (2) exploration noise on all 10 r17w seeds: sampled actions (--sampled) at u 1, 0.5, 0 on the primary test seeds, output compare_sampled/.
# Starts when exact_eval.sh and switch_traces.sh have ended. CPU only, at most 5 at once.
V=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python3}
while pgrep -f "exact_eval.sh|switch_traces.sh" > /dev/null; do sleep 120; done
DIAG="1,1,1 0.75,0.75,0.75 0.5,0.5,0.5 0.25,0.25,0.25 0,0,0"
J=()
for s in 11 12 13 14 15 16 17 18 19 20; do J+=("compare_fresh deploylong7mr17w $s | --seed0 30000 --exact --u $DIAG"); done
for a in c17lagK c17wc c17ep; do for s in 11 12 13 14 15; do J+=("compare_fresh deploylong7m$a $s | --seed0 30000 --exact --u $DIAG"); done; done
for s in 11 12 13 14 15 16 17 18 19 20; do J+=("compare_fresh deploylong7mc17lagBmid $s | --seed0 30000 --exact --u 1,1,1"); done
for a in c17lagCtight c17lagCmin; do for s in 11 12 13 14 15; do J+=("compare_fresh deploylong7m$a $s | --seed0 30000 --exact --u 1,1,1"); done; done
for s in 11 12 13 14 15 16 17 18 19 20; do J+=("compare_fresh deploylong7mc17plain $s | --seed0 30000 --exact --u 1,1,1"); done
for c in 0.04 0.06 0.08; do for s in 11 12 13 14 15; do J+=("compare_fresh deploylong7mc17plainW $s _cmd$c | --seed0 30000 --exact --u 1,1,1 --command $c"); done; done
for s in 11 12 13 14 15; do J+=("compare_fresh deploylong7mc17plainW $s | --seed0 30000 --exact --u 1,1,1"); done
for s in 11 12 13 14 15 16 17 18 19 20; do J+=("compare_sampled deploylong7mr17w $s | --seed0 10000 --sampled --u 1,1,1 0.5,0.5,0.5 0,0,0"); done
running() { ls $V/compare_fresh/*.running $V/compare_sampled/*.running 2>/dev/null | wc -l; }
mkdir -p $V/compare_fresh/logs $V/compare_sampled/logs
for j in "${J[@]}"; do
  head=${j%%|*}; args=${j#*|}; set -- $head; od=$1; arm=$2; s=$3; tag=${4:-}
  [ -f $V/$od/${arm}_s$s$tag.json ] && continue
  while [ $(running) -ge 5 ]; do sleep 30; done
  touch $V/$od/${arm}_s$s$tag.running
  (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py $arm $s --walks 100 --outdir $od --tag "$tag" $args > $V/$od/logs/${arm}_s$s$tag.log 2>&1; rm -f $V/$od/${arm}_s$s$tag.running; echo "done $od $arm s$s$tag $(date '+%d %b %H:%M')") &
  sleep 2
done
wait; echo "CPU ROUND 4 DONE $(date '+%d %b %H:%M')"
