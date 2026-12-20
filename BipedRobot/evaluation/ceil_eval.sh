#!/bin/bash
# 18 Nov 03:40: rerun of the ceiling-matched evaluations registered 17 Nov 20:05 (the first attempt failed at argument parsing: a budget starting with "-" read as an option;
# nothing was evaluated). Same protocol, --exact; one setting per call, written --u=..., tags _ceil25 and _ceil0. Output compare_exact/.
V=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python3}; O=$V/compare_exact
for s in 11 12 13 14 15 16 17 18 19 20; do for x in "_ceil25:0.0728,0.0347,-0.1369" "_ceil0:-0.1772,-0.2153,-0.3"; do tag=${x%%:*}; u=${x#*:}
  [ -f $O/deploylong7mr17w_s$s$tag.json ] && continue
  while [ $(pgrep -fc "outdir compare_exact") -ge 6 ]; do sleep 20; done
  (cd $(cd "$(dirname "$0")/../.." && pwd); CUDA_VISIBLE_DEVICES="" nice -n 15 $PY $V/compare_eval.py deploylong7mr17w $s --walks 100 --seed0 10000 --outdir compare_exact --tag $tag --exact --u=$u > $O/logs/deploylong7mr17w_s$s$tag.log 2>&1; echo "done s$s$tag $(date '+%d %b %H:%M')") &
  sleep 2; done; done
wait; echo "CEIL DONE $(date '+%d %b %H:%M')"
