#!/bin/bash
# 18 Nov 20:07 (WORKING_RULES 18 Nov, same time): hardware-policy evaluation as each run finishes: compare_eval (grid, harsh robot-like line 40 ms + 1.75 deg play,
# switch, exact at r18's rates, load) -> compare_r18b/; robotline_switch.py check and both switches (registered line of 13 Nov) -> hw_robotline.jsonl.
V=$(cd "$(dirname "$0")" && pwd); R=$(cd "$(dirname "$0")/.." && pwd); PY=${PY:-python3}; O=$V/compare_r18b; mkdir -p $O/logs
UB="1,1,1 0.75,0.75,0.75 0.5,0.5,0.5 0.25,0.25,0.25 0,0,0"
J="deploylong7mr18c:11 deploylong7mr18c:12 deploylong7mr18c:13 deploylong7mr18c:14 deploylong7mr18c:15 deploylong7mr18ccaps:11 deploylong7mr18ccaps:12 deploylong7mr18ccaps:13 deploylong21mr18c:11 deploylong7mr18b:14 deploylong7mr18b:15"
jobs() { ls $V/compare_primary/*.running $V/compare_r18b/*.running 2>/dev/null | wc -l; }  # 18 Nov 20:24: at most 3 evaluations at once, as the other waiters
while true; do
  left=0
  for x in $J; do a=${x%%:*}; s=${x##*:}
    D=$R/checkpoints/fast_${a}_20261102_seed$s/seed_$s
    done_ce=$([ -f $O/${a}_s$s.json ] && echo 1 || echo 0); done_rl=$(grep -c "\"arm\": \"$a\", \"seed\": $s" $V/hw_robotline.jsonl 2>/dev/null); done_rl=${done_rl:-0}  # 19 Nov: grep -c prints 0 and fails, so || echo 0 gave "0 0"
    tries=$(cat $O/${a}_s${s}_rl.tries 2>/dev/null || echo 0); [ "$done_ce" = 1 ] && [ "$tries" -ge 2 ] && continue  # 19 Nov: a robot-line test that failed twice is not retried
    [ "$done_ce" = 1 ] && [ "$done_rl" -ge 3 ] && continue
    left=$((left+1))
    [ -f $D/sb3_her_final.pt ] || continue
    [ -f $O/${a}_s$s.running ] && continue
    [ $(jobs) -ge 3 ] && continue
    touch $O/${a}_s$s.running
    (cd $(cd "$(dirname "$0")/../.." && pwd)
     [ "$done_ce" = 1 ] || CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py $a $s --walks 100 --seed0 10000 --outdir compare_r18b --exact --load --u $UB --robot --robot_u 1,1,1 0.5,0.5,0.5 0,0,0 --switch "1,1,1>0,0,0" "0,0,0>1,1,1" > $O/logs/${a}_s$s.log 2>&1
     if [ "$done_rl" -lt 3 ]; then echo $((tries+1)) > $O/${a}_s${s}_rl.tries; for m in check sw10 sw01; do case $m in check) args="check $a $s";; sw10) args="switch $a $s 1 0";; sw01) args="switch $a $s 0 1";; esac; CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/robotline_switch.py $args 2>>$O/logs/${a}_s${s}_rl.err | sed "s/^{/{\"arm\": \"$a\", \"seed\": $s, \"mode\": \"$m\", /" >> $V/hw_robotline.jsonl; done; fi
     rm -f $O/${a}_s$s.running; echo "done $a s$s $(date '+%d %b %H:%M')") &
    sleep 5
  done
  [ $left -eq 0 ] && { wait; echo "HW EVAL DONE $(date '+%d %b %H:%M')"; exit 0; }
  sleep 300
done
