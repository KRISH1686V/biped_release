#!/bin/bash
# Final list, 15 Nov 07:52: replaces primary_eval3.sh (stopped with no job running; it waited for the tight / min seeds dequeued 14 Nov 17:42). Tuned Lagrangian
# c17lagBmid 11-20, the five collapsed c17lagBtight / c17lagBmin runs, and the re-tuned Lagrangian c17lagCtight / c17lagCmin 11-15. Same evaluation, flags and blinding.
# Primary evaluation (WORKING_RULES 12 Nov 21:0x): runs each arm's 100-episode evaluation on test seeds 10000-10099 as soon as its training ends.
# Outputs go to compare_primary/ and are NOT to be read until every arm is done (blinded); this script only prints completion lines.
V=$(cd "$(dirname "$0")" && pwd); R=$(cd "$(dirname "$0")/.." && pwd); PY=${PY:-python3}
O=$V/compare_primary; mkdir -p $O/logs
BUD="r17wNR:13"
OFF=""; for s in 11 12 13 14 15 16 17 18 19 20; do OFF="$OFF c17lagBmid:$s"; done; OFF="$OFF c17lagBtight:11 c17lagBtight:14 c17lagBmin:11 c17lagBmin:13 c17lagBmin:14"; for a in c17lagCtight c17lagCmin; do for s in 11 12 13 14 15; do OFF="$OFF $a:$s"; done; done
PPO=""
UB="1,1,1 0.75,0.75,0.75 0.5,0.5,0.5 0.25,0.25,0.25 0,0,0 0.25,1,1 0,1,1 1,0.25,1 1,0,1 1,1,0.25 1,1,0 0.323,0.285,0.113"
jobs() { ls $O/*.running 2>/dev/null | wc -l; }
start() { # tag arm seed extra...
  local tag=$1 arm=$2 s=$3; shift 3
  [ -f $O/${arm}_s$s$tag.json ] && return 0; [ -f $O/${arm}_s$s$tag.running ] && return 0
  local D=$R/checkpoints/fast_${arm}_20261102_seed$s/seed_$s
  [ -f $D/sb3_her_final.pt ] || [ -f $D/ppo_final.zip ] || return 1
  [ -f $R/runs/fast_${arm}_20261102_seed$s/seed_$s/resolved_config.yaml ] || return 1
  while [ $(jobs) -ge 3 ]; do sleep 60; done
  touch $O/${arm}_s$s$tag.running
  (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py $arm $s --walks 100 --seed0 10000 --outdir compare_primary --tag "$tag" "$@" > $O/logs/${arm}_s$s$tag.log 2>&1; rm -f $O/${arm}_s$s$tag.running; echo "done $arm s$s$tag $(date '+%d %b %H:%M')") &
  sleep 5; return 0
}
while true; do
  left=0
  for x in $BUD; do a=deploylong7m${x%%:*}; s=${x##*:}; start "" $a $s --u $UB --robot --robot_u 1,1,1 0.5,0.5,0.5 0,0,0 --switch "1,1,1>0,0,0" "0,0,0>1,1,1" || left=$((left+1)); [ -f $O/${a}_s$s.json ] || left=$((left+1)); done
  for x in $OFF; do a=deploylong7m${x%%:*}; s=${x##*:}; start "" $a $s --u 1,1,1 --robot || left=$((left+1)); [ -f $O/${a}_s$s.json ] || left=$((left+1))
    if [ "${x%%:*}" = "c17plain" ]; then for c in 0.04 0.06 0.08; do start "_cmd$c" $a $s --u 1,1,1 --command $c || true; [ -f $O/${a}_s${s}_cmd$c.json ] || left=$((left+1)); done; fi; done
  for x in $PPO; do a=${x%%:*}; s=${x##*:}; start "" $a $s --u 1,1,1 --robot || left=$((left+1)); [ -f $O/${a}_s$s.json ] || left=$((left+1)); done
  [ $left -eq 0 ] && { wait; echo "ALL PRIMARY EVALUATIONS DONE $(date '+%d %b %H:%M')"; exit 0; }
  sleep 300
done
