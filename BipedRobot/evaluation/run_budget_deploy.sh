#!/bin/bash
# As run_budget_next.sh, for policies that read only what the real robot can measure: the critic still sees true speed and balances, the policy does not.
# Usage: run_budget_deploy.sh ARM CONFIG SEED
set -u
A=$1; C=$2; S=$3
R=$(cd "$(dirname "$0")/../.." && pwd); PY=${PY:-python3}; V=BipedRobot/evaluation
N=fast_${A}_20261102_seed$S; L=${A}_s$S
TOTAL=3000000; [[ $A == *long5m* ]] && TOTAL=4800000
K=$((TOTAL / 12)); RAMP=0.4
# long7m: more steps only. The ramp still ends at 1.92M as in long5m, and checkpoints land on the same steps, so the two can be compared directly.
[[ $A == *long7m* ]] && { TOTAL=7200000; K=400000; RAMP=0.26666666666666666; }
# long21m (15 Nov 2026, equal steps): 3 x 7.2M. The difficulty ramp still ends at 1.92M (0.0888... x 21.6M) and checkpoints every 400k, as long7m.
[[ $A == *long21m* ]] && { TOTAL=21600000; K=400000; RAMP=0.08888888888888889; }
# capsft (28 Nov 2026, ROUND 28): fine-tuning from the robot pick r18bGcaps s11, 2.4M steps, checkpoints every 400k, difficulty ramp over the first 0.8M.
[[ $A == *capsft* ]] && { TOTAL=2400000; K=400000; RAMP=0.3333333333333333; }
# caps: policy smoothness as a training loss. Each weight pulls about a quarter as hard as the critic's action gradient, measured on the 4.8M policies (|dQ/da| 0.4-0.6, step 1.9-2.2, noisy gap 0.44-0.51).
EXTRA=""; [[ $A == *caps* ]] && EXTRA="--caps_t 0.03 --caps_s 0.14 --caps_sigma 0.01"
# capsft: warm start (actor, EMA actor, critics) from the pick's final checkpoint and its final temperature (alpha 0.0236 in its progress.csv)
INIT=$R/BipedRobot/checkpoints/fast_deploylong7mr18bGcaps_20261102_seed11/seed_11/sb3_her_final.pt; IALPHA=0.0236
# capsft...OFF (30 Nov 2026, RA-L hardware baseline): the budgets-off fine-tune starts from the budgets-off policy (r18bGcapsOFF) of the SAME seed and its final temperature
if [[ $A == *capsft*OFF* ]]; then
  P=fast_deploylong7mr18bGcapsOFF_20261102_seed$S; INIT=$R/BipedRobot/checkpoints/$P/seed_$S/sb3_her_final.pt
  IALPHA=$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="alpha") c=i} END{print $c}' $R/BipedRobot/runs/$P/seed_$S/progress.csv)
  [ -f "$INIT" ] && [ -n "$IALPHA" ] || { echo "FAIL init $N (no $INIT or alpha)"; exit 1; }
fi
[[ $A == *capsft* ]] && EXTRA="$EXTRA --init_from $INIT --init_alpha $IALPHA"
# capsftA2 / capsftA10 (28 Nov 2026, ROUND 29): as capsft, plus the anchor toward the warm-start actor (fast/train.py --anchor), weight 2 or 10
[[ $A == *capsftA2* ]] && EXTRA="$EXTRA --anchor 2"
[[ $A == *capsftA10* ]] && EXTRA="$EXTRA --anchor 10"
M=${HOME}/.biped_mps
[ -S $M/pipe/control ] && export CUDA_MPS_PIPE_DIRECTORY=$M/pipe CUDA_MPS_LOG_DIRECTORY=$M/log
cd $R/BipedRobot
nice -n 5 $PY fast/train.py --config $C --exp_name $N --seed $S --n_envs 8 --total_steps $TOTAL --realism full --mode graph --log_dir runs --checkpoint_dir checkpoints --plain_ckpt \
  --difficulty_ramp $RAMP --layer_norm --avg_q --ema_tau 0.002 --asym --mirror --save_every $K --actor_hide achieved,levels --save_critic $EXTRA > runs/$N.log 2>&1 || { echo "FAIL train $N"; exit 1; }
cd $R
D=BipedRobot/checkpoints/$N/seed_$S; RC=BipedRobot/runs/$N/seed_$S/resolved_config.yaml
if [[ $A == *cmd* ]]; then B=all_loose; B30=all_loose; else B=all; B30=all_loose,all_mid,all_tight; fi
mkdir -p $V/deploy
$PY $V/avg_ckpts.py $V/deploy/${L}_last4.pt $D/sb3_her_model_$((TOTAL - 3 * K))_steps.pt $D/sb3_her_model_$((TOTAL - 2 * K))_steps.pt $D/sb3_her_model_$((TOTAL - K))_steps.pt $D/sb3_her_final.pt
for T in "medium 0 10 7000:7030 $B medium" "full 0 10 7000:7030 $B full" "full 1 10 9200:9230 $B full_push_10s" "full 1 30 9230:9260 $B30 full_push_30s"; do
  set -- $T
  nice -n 5 $PY $V/survive_eval.py $L $D/sb3_her_final.pt $RC $V/deploy/${L}_$6.json $1 $2 $3 $4 $5 > /dev/null 2>&1 || echo "FAIL eval $L $6" &
  nice -n 5 $PY $V/survive_eval.py $L $V/deploy/${L}_last4.pt $RC $V/deploy/${L}_last4_$6.json $1 $2 $3 $4 $5 > /dev/null 2>&1 || echo "FAIL eval $L last4 $6" &
done
wait
echo "evaluated $N $(date +%H:%M)"
