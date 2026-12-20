#!/bin/bash
# (OFF, WORKING_RULES 30 Nov) stage 2: start the budgets-off fine-tune of each seed as soon as that seed's stage-1 training (r18bGcapsOFF) has ended.
cd "$(dirname "$0")"
R=$(cd "$(dirname "$0")/.." && pwd)
left="11 12 13 14 15"
while [ -n "$left" ]; do
  next=""
  for s in $left; do
    N1=fast_deploylong7mr18bGcapsOFF_20261102_seed$s
    if [ -f $R/checkpoints/$N1/seed_$s/sb3_her_final.pt ] && ! pgrep -f "exp_name $N1 " > /dev/null; then
      echo "start stage 2 seed $s $(date '+%d %b %H:%M')"
      echo "deploylong7mr18bGRcapsftA2W90OFF config/v2_deploy_budget_alpha30_r18bGRftW90OFF_fit.yaml $s  # started $(date '+%d %b %H:%M') by off_stage2.sh" >> queue_off.txt.started
      (setsid nohup ./run_method.sh deploylong7mr18bGRcapsftA2W90OFF config/v2_deploy_budget_alpha30_r18bGRftW90OFF_fit.yaml $s >> queue_runs.log 2>&1 &)
      sleep 60
    else
      next="$next $s"
    fi
  done
  left=$(echo $next)
  [ -n "$left" ] && sleep 120
done
echo "all stage 2 started $(date '+%d %b %H:%M')"
