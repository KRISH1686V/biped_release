#!/bin/bash
# 17 Nov 20:38: round 4 (WORKING_RULES 17 Nov, same time). Same protocol and flags as primary_eval8.sh, plus --exact. Output compare_primary/.
V=$(cd "$(dirname "$0")" && pwd); R=$(cd "$(dirname "$0")/.." && pwd); PY=${PY:-python3}
O=$V/compare_primary; mkdir -p $O/logs
BUD=""; for s in 13 14 15; do BUD="$BUD deploylong7mr17wSF45:$s"; done; for s in 16 17 18 19 20; do BUD="$BUD deploylong7mc17lagK:$s deploylong7mc17wc:$s"; done
for s in 11 12 13 14 15; do BUD="$BUD deploylong7mr17wNC:$s"; done; for s in 11 12 13; do BUD="$BUD deploylong7mr17wNG:$s"; done
OFF=""; for s in 16 17 18 19 20; do OFF="$OFF deploylong7mc17lagCtight:$s deploylong7mc17lagCmin:$s"; done
UB="1,1,1 0.75,0.75,0.75 0.5,0.5,0.5 0.25,0.25,0.25 0,0,0 0.25,1,1 0,1,1 1,0.25,1 1,0,1 1,1,0.25 1,1,0 0.323,0.285,0.113"
jobs() { ls $O/*.running 2>/dev/null | wc -l; }
start() { local tag=$1 arm=$2 s=$3; shift 3
  [ -f $O/${arm}_s$s$tag.json ] && return 0; [ -f $O/${arm}_s$s$tag.running ] && return 0
  [ -f $R/checkpoints/fast_${arm}_20261102_seed$s/seed_$s/sb3_her_final.pt ] || return 1
  [ -f $R/runs/fast_${arm}_20261102_seed$s/seed_$s/resolved_config.yaml ] || return 1
  while [ $(jobs) -ge 3 ]; do sleep 60; done
  touch $O/${arm}_s$s$tag.running
  (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py $arm $s --walks 100 --seed0 10000 --outdir compare_primary --tag "$tag" --exact "$@" > $O/logs/${arm}_s$s$tag.log 2>&1; rm -f $O/${arm}_s$s$tag.running; echo "done $arm s$s$tag $(date '+%d %b %H:%M')") &
  sleep 5; return 0; }
while true; do
  left=0
  for x in $BUD; do a=${x%%:*}; s=${x##*:}; start "" $a $s --u $UB --robot --robot_u 1,1,1 0.5,0.5,0.5 0,0,0 --switch "1,1,1>0,0,0" "0,0,0>1,1,1" || left=$((left+1)); [ -f $O/${a}_s$s.json ] || left=$((left+1)); done
  for x in $OFF; do a=${x%%:*}; s=${x##*:}; start "" $a $s --u 1,1,1 --robot || left=$((left+1)); [ -f $O/${a}_s$s.json ] || left=$((left+1)); done
  [ $left -eq 0 ] && { wait; echo "ALL ROUND-4 EVALUATIONS DONE $(date '+%d %b %H:%M')"; exit 0; }
  sleep 300
done
