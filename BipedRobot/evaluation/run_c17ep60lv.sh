#!/bin/bash
# 19 Dec 2026: Train c17ep60LV (60-s retrained episode-total baseline, seeds 11-15) in parallel on RTX 4080 via CUDA MPS.
set -u
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-python3}
C=config/v2_deploy_budget_alpha30_c17ep60_fit.yaml
M=${HOME}/.biped_mps
[ -S $M/pipe/control ] && export CUDA_MPS_PIPE_DIRECTORY=$M/pipe CUDA_MPS_LOG_DIRECTORY=$M/log

cd $R/BipedRobot
PIDS=()
for S in 11 12 13 14 15; do
  A=deploylong7mc17ep60LV
  N=fast_${A}_20261102_seed$S
  [ -f checkpoints/$N/seed_$S/sb3_her_final.pt ] && { echo "SKIP $N (already done)"; continue; }
  rm -rf runs/$N checkpoints/$N
  nice -n 5 $PY fast/train.py \
    --config $C --exp_name $N --seed $S --n_envs 8 --total_steps 7200000 \
    --realism full --mode graph --log_dir runs --checkpoint_dir checkpoints --plain_ckpt \
    --difficulty_ramp 0.26666666666666666 --layer_norm --avg_q --ema_tau 0.002 \
    --asym --mirror --save_every 400000 --actor_hide achieved --save_critic \
    > runs/$N.log 2>&1 &
  PIDS+=($!)
  sleep 4
done

FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "C17EP60LV_TRAIN_DONE fail=$FAIL $(date '+%Y-%m-%d %H:%M:%S')"
exit $FAIL
