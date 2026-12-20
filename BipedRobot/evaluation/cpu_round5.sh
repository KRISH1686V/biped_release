#!/bin/bash
# 18 Nov 04:21 (WORKING_RULES 18 Nov, same time). CPU, at most 5 at once, primary protocol (100 walks, test seeds 10000-10099) unless stated:
# (1) r18b seeds 11-13 on the full confirmatory grid (+ robot-like and switch), --exact at r18b's own rates, output compare_r18b/;
# (2) robustness at matched speed: c17plainW seeds 11-15 on the robot-like line at commands 0.04, 0.06, 0.08, output compare_robotspeed/;
# (3) 30-s walks: r17w seeds 11-20 and c17ep seeds 11-15 at u 1, 0.5, 0, --steps 1500, 50 walks, output compare_long/;
# (4) r17wSF45 seeds 11-13 with --exact at its own floor, output compare_exact/ (seeds 14-15 when trained: primary_eval9 then a rerun here).
V=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python3}
UB="1,1,1 0.75,0.75,0.75 0.5,0.5,0.5 0.25,0.25,0.25 0,0,0"
J=()
for s in 11 12 13; do J+=("compare_r18b deploylong7mr18b $s | --walks 100 --seed0 10000 --exact --u $UB --robot --robot_u 1,1,1 0.5,0.5,0.5 0,0,0 --switch 1,1,1>0,0,0 0,0,0>1,1,1"); done
for c in 0.04 0.06 0.08; do for s in 11 12 13 14 15; do J+=("compare_robotspeed deploylong7mc17plainW $s _cmd$c | --walks 100 --seed0 10000 --u 1,1,1 --robot --command $c"); done; done
for s in 11 12 13 14 15 16 17 18 19 20; do J+=("compare_long deploylong7mr17w $s | --walks 50 --seed0 10000 --exact --steps 1500 --u 1,1,1 0.5,0.5,0.5 0,0,0"); done
for s in 11 12 13 14 15; do J+=("compare_long deploylong7mc17ep $s | --walks 50 --seed0 10000 --exact --steps 1500 --u 1,1,1 0.5,0.5,0.5 0,0,0"); done
for s in 11 12 13; do J+=("compare_exact deploylong7mr17wSF45 $s | --walks 100 --seed0 10000 --exact --u $UB"); done
running() { ls $V/compare_r18b/*.running $V/compare_robotspeed/*.running $V/compare_long/*.running $V/compare_exact/*.running 2>/dev/null | wc -l; }
for d in compare_r18b compare_robotspeed compare_long compare_exact; do mkdir -p $V/$d/logs; done
for j in "${J[@]}"; do
  head=${j%%|*}; args=${j#*|}; set -- $head; od=$1; arm=$2; s=$3; tag=${4:-}
  [ -f $V/$od/${arm}_s$s$tag.json ] && continue
  while [ $(running) -ge 5 ]; do sleep 30; done
  touch $V/$od/${arm}_s$s$tag.running
  (cd $(cd "$(dirname "$0")/../.." && pwd); set -f; CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py $arm $s --outdir $od --tag "$tag" $args > $V/$od/logs/${arm}_s$s$tag.log 2>&1; rm -f $V/$od/${arm}_s$s$tag.running; echo "done $od $arm s$s$tag $(date '+%d %b %H:%M')") &
  sleep 2
done
wait; echo "CPU ROUND 5 DONE $(date '+%d %b %H:%M')"
