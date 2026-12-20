#!/bin/bash
# 16 Nov 22:07: round 3 (WORKING_RULES 16 Nov, same time). Same protocol, flags and output folder as primary_eval5.sh (100 episodes, test seeds 10000-10099).
# Comparison arms go to compare_primary/: c17wc 11-15 and r17wh 13-15 (every budget-arm setting), c17plainW 11-15 (command 0.1 plus 0.04, 0.06, 0.08, as c17plain).
# The diagnostic c17K0 s11 goes to compare_diag/ (not a comparison arm; may be read as soon as it is done). This script only prints completion lines.
V=$(cd "$(dirname "$0")" && pwd); R=$(cd "$(dirname "$0")/.." && pwd); PY=${PY:-python3}
mkdir -p $V/compare_primary/logs $V/compare_diag/logs
BUD=""; for s in 11 12 13 14 15; do BUD="$BUD deploylong7mc17wc:$s"; done; for s in 13 14 15; do BUD="$BUD deploylong7mr17wh:$s"; done
DIAG="deploylong7mc17K0:11"
OFF=""; for s in 11 12 13 14 15; do OFF="$OFF c17plainW:$s"; done
UB="1,1,1 0.75,0.75,0.75 0.5,0.5,0.5 0.25,0.25,0.25 0,0,0 0.25,1,1 0,1,1 1,0.25,1 1,0,1 1,1,0.25 1,1,0 0.323,0.285,0.113"
jobs() { ls $V/compare_primary/*.running $V/compare_diag/*.running 2>/dev/null | wc -l; }
start() { # outdir tag arm seed extra...
  local od=$1 tag=$2 arm=$3 s=$4; shift 4; local O=$V/$od
  [ -f $O/${arm}_s$s$tag.json ] && return 0; [ -f $O/${arm}_s$s$tag.running ] && return 0
  local D=$R/checkpoints/fast_${arm}_20261102_seed$s/seed_$s
  [ -f $D/sb3_her_final.pt ] || return 1
  [ -f $R/runs/fast_${arm}_20261102_seed$s/seed_$s/resolved_config.yaml ] || return 1
  while [ $(jobs) -ge 3 ]; do sleep 60; done
  touch $O/${arm}_s$s$tag.running
  (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py $arm $s --walks 100 --seed0 10000 --outdir $od --tag "$tag" "$@" > $O/logs/${arm}_s$s$tag.log 2>&1; rm -f $O/${arm}_s$s$tag.running; echo "done $od $arm s$s$tag $(date '+%d %b %H:%M')") &
  sleep 5; return 0
}
SW=(--u $UB --robot --robot_u 1,1,1 0.5,0.5,0.5 0,0,0 --switch "1,1,1>0,0,0" "0,0,0>1,1,1")
while true; do
  left=0
  for x in $DIAG; do a=${x%%:*}; s=${x##*:}; start compare_diag "" $a $s "${SW[@]}" || left=$((left+1)); [ -f $V/compare_diag/${a}_s$s.json ] || left=$((left+1)); done
  for x in $BUD; do a=${x%%:*}; s=${x##*:}; start compare_primary "" $a $s "${SW[@]}" || left=$((left+1)); [ -f $V/compare_primary/${a}_s$s.json ] || left=$((left+1)); done
  for x in $OFF; do a=deploylong7m${x%%:*}; s=${x##*:}; start compare_primary "" $a $s --u 1,1,1 --robot || left=$((left+1)); [ -f $V/compare_primary/${a}_s$s.json ] || left=$((left+1))
    for c in 0.04 0.06 0.08; do start compare_primary "_cmd$c" $a $s --u 1,1,1 --command $c || true; [ -f $V/compare_primary/${a}_s${s}_cmd$c.json ] || left=$((left+1)); done; done
  [ $left -eq 0 ] && { wait; echo "ALL ROUND-3 EVALUATIONS DONE $(date '+%d %b %H:%M')"; exit 0; }
  sleep 300
done
