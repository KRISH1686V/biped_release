# One Biped Policy, Three Run-Time Cost Budgets

**Exact Hindsight Relabeling of Rolling-Window Budgets in Soft Actor-Critic**

This repository contains the MuJoCo training environment, SAC + Hindsight Budget Relabeling implementation, automated test suite, simulation evaluation scripts, comparison baselines, pre-finetuning and final real-robot checkpoints/exports, Raspberry Pi deployment runner, paper figures (`figures_v1`, `figures_v3`, `figures_v4`, `figures_v5`), and hardware demo video (`media/best_robot_walks_ral_17dec.mp4`).

---

## Repository Structure

- `BipedRobot/`
  - `envs/` — `HERLocoEnv`, MuJoCo XML/mesh assets (`robotV2` 1.66 kg 12-servo biped and OP3 model), mirroring, and domain randomization.
  - `fast/` — GPU SAC + Hindsight Experience Replay trainer (`train.py`), PPO baseline (`train_ppo.py`), rolling-window & episode budget wrappers (`budget_env.py`, `budget_replay.py`), `ValidLocoEnv` (`valid_env.py`), `gait_costs.py`, `learner.py`, and `collector.py`.
  - `her/` — SB3 HER / Budget-HER replay buffer wrappers (`sac_her.py`, `budget_her_replay_buffer.py`).
  - `config/` — YAML configurations for main runs, ablations, baselines, and hardware fine-tuning.
  - `evaluation/` — Full evaluation & analysis scripts (`compare_eval.py`, `long60_switch_eval.py`, `generalize_eval.py`, `budget_eval.py`, `survive_eval.py`, `value_bias.py`, `robotline_switch.py`, `primary_analysis.py`, `robot_dial_analysis.py`, `servo_fit/`).
  - `tests/` — Automated unit and integration test suite (`pytest` + default-path digest check).
  - `checkpoints/` & `runs/` — Final checkpoints (`sb3_her_final.pt`, `ppo_final.zip`) and `resolved_config.yaml` files for:
    - **Main Method:** `deploylong7mr17w` (10 seeds), `deploylong7mr17wLV` (5 seeds), `deploylong21mr17wL` / `deploylong21mr17wh` / `deploylong21mr17wcat` (3x steps), and ablations (`r17wS`, `r17wSF45`, `r17wP`, `r17wNC`, `r17wNG`, `r17wNR`, `r17wW50`, `r17wW200`, `r17wcat`, `r17wh`, `r15s`, `r16m`).
    - **Pre-Finetuning Hardware Policies:** `deploylong7mr18bGcaps` (seed 11 initial hardware policy), `deploylong7mr18bGRcaps`, `deploylong7mr18b*`, `deploylong7mr18c*`.
    - **Final Hardware-Deployed Policies:** `deploylong7mr18bGRcapsftA2W90` (`walker_main`), `deploylong7mr18bGRcapsftA2`, `walker_main_real_v1/v2/lift`, `walker_sym_lift`.
    - **All Comparison Baselines:** episode-total relabeling (`c17ep`, `c17epLV`, `c17ep60LV`), Sauté-style (`c17sauteLV`), limit-conditioned Lagrangian (`c17lagK`), budget-weighted penalty (`c17wc`), per-limit Lagrangians (`c17lag*`, `c17lagB*`, `c17lagC*`), PID-Lagrangian (`c17pid*`), Constraints-as-Terminations (`c17cat*`), fixed penalties (`c17pen01/03/10`), budgets-off SAC/PPO (`c17plain`, `c17plainW`, `ppolong7mc17plain`), Lagrangian tuning rounds (`c17K*`, `c17L*`), and hardware baseline controls (`*OFF`, `*CATMIN`).
- `robot_runner/` — Standalone 50 Hz Raspberry Pi hardware controller (`run_policy.py`), servo/IMU diagnostics (`robot_test.py`), heading checker (`robot_heading.py`), policy exporter (`export_policy.py`, `export_replay.py`), candidate evaluator (`eval_real_candidates.py`), and exported `.npz` policies under `robot_runner/policies/`.
- `scripts/` — One-command visual simulator (`watch_walk.py`) and simulation evaluation CLI (`evaluate_sim.py`).
- `figures/` — Generated publication figures (`figures_v1/`, `figures_v3/`, `figures_v4/`, `figures_v5/`) and plotting scripts (`figures/scripts/`).
- `media/` — Hardware demonstration video (`best_robot_walks_ral_17dec.mp4`).

---

## 1. Installation

Python 3.10+ (tested on Python 3.11) is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **GPU training note:** All MuJoCo evaluations and tests run on CPU out of the box. For CUDA-accelerated training (`BipedRobot/fast/train.py`), install the matching CUDA PyTorch wheel (e.g., `python -m pip install "torch>=2.8.0,<3.0" --index-url https://download.pytorch.org/whl/cu126`).

---

## 2. Running Commands: Watch the Robot Walk & Simulation Evaluation

All commands below assume your working directory is the cloned repository root.

### Watch the Robot Walk in 3D MuJoCo (One Command)

```bash
# Launch live interactive 3D MuJoCo window for the specified arm & seed (auto-saves walk_log.csv + summary.json under sim_logs/)
python scripts/watch_walk.py --arm deploylong7mr17w --seed 11

# Watch a mid-walk budget tightening switch (u = 1,1,1 -> 0,0,0 at t = 5 s)
python scripts/watch_walk.py --arm deploylong7mr17w --seed 11 --switch "1,1,1>0,0,0" --seconds 12

# Repeat continuously until you close the MuJoCo window
python scripts/watch_walk.py --arm deploylong7mr17w --seed 11 --loop

# Watch another arm (e.g. episode-total baseline or hardware-ready policy)
python scripts/watch_walk.py --arm deploylong7mc17ep --seed 11
python scripts/watch_walk.py --arm deploylong7mr18bGRcapsftA2W90 --seed 13
```

Equivalent shortcut via `evaluate_sim.py --view`:

```bash
python scripts/evaluate_sim.py --arm deploylong7mr17w --seed 11 --view
```

### Batch Simulation Evaluation (`scripts/evaluate_sim.py`)

```bash
# 1. List all 96 included checkpoint arms and their seeds
python scripts/evaluate_sim.py --list

# 2. Evaluate the main rolling-window policy across tight/mid/loose budgets (u = 1.0, 0.5, 0.0)
python scripts/evaluate_sim.py --arm deploylong7mr17w --seed 11 --walks 5

# 3. Test mid-walk budget tightening (u = 1,1,1 -> 0,0,0 at step 250 / 5.0 s)
python scripts/evaluate_sim.py --arm deploylong7mr17w --seed 11 --walks 5 --switch "1,1,1>0,0,0"

# 4. Evaluate under simulated hardware mismatch (gear play + 40 ms delay) and lateral pushes
python scripts/evaluate_sim.py --arm deploylong7mr17w --seed 11 --walks 5 --robot --push

# 5. Evaluate individual-limit / custom budgets and speed commands
python scripts/evaluate_sim.py --arm deploylong7mr17w --seed 11 --walks 5 \
  --command 0.12 --u 1,1,1 0,1,1 1,0,1 1,1,0
```

### Comparing Included Baselines (`compare_eval.py` via `scripts/evaluate_sim.py`)

```bash
# Episode-total hindsight relabeling (hidden levels)
python scripts/evaluate_sim.py --arm deploylong7mc17ep --seed 11 --walks 5 --u 1,1,1 0.5,0.5,0.5 0,0,0

# Limit-conditioned Lagrangian (CCPO-style) & budget-weighted penalty
python scripts/evaluate_sim.py --arm deploylong7mc17lagK --seed 11 --walks 5 --u 1,1,1 0.5,0.5,0.5 0,0,0
python scripts/evaluate_sim.py --arm deploylong7mc17wc --seed 11 --walks 5 --u 1,1,1 0.5,0.5,0.5 0,0,0

# Per-limit specialists (CaT, per-limit Lagrangian, fixed penalty) & budgets-off SAC / PPO
python scripts/evaluate_sim.py --arm deploylong7mc17catmin --seed 11 --walks 5 --u 1,1,1
python scripts/evaluate_sim.py --arm deploylong7mc17lagCmin --seed 11 --walks 5 --u 1,1,1
python scripts/evaluate_sim.py --arm deploylong7mc17pen03 --seed 11 --walks 5 --u 1,1,1
python scripts/evaluate_sim.py --arm deploylong7mc17plain --seed 11 --walks 5 --u 1,1,1
python scripts/evaluate_sim.py --arm ppolong7mc17plain --seed 11 --walks 5 --u 1,1,1
```

### Paper Evaluation Protocols (`BipedRobot/evaluation/`)

```bash
# Primary 100-walk MuJoCo protocol (with exact bucket window checks)
PYTHONPATH=. python BipedRobot/evaluation/compare_eval.py deploylong7mr17w 11 \
  --walks 100 --seed0 10000 --exact \
  --u 1,1,1 0.75,0.75,0.75 0.5,0.5,0.5 0.25,0.25,0.25 0,0,0 \
  --outdir results_out

# 60-s horizon (3000 steps) comparison: rolling window vs. episode-total & retrained 60-s episode-total
PYTHONPATH=. python BipedRobot/evaluation/long60_switch_eval.py deploylong7mr17wLV 11 --walks 10
PYTHONPATH=. python BipedRobot/evaluation/long60_switch_eval.py deploylong7mc17epLV 11 --walks 10 --episode_allowance 500
PYTHONPATH=. python BipedRobot/evaluation/long60_switch_eval.py deploylong7mc17ep60LV 11 --walks 10 --episode_allowance 3000 --keep_cumulative

# Generalization under perturbed physics / terrain (speeds, friction, mass, slopes, pushes)
PYTHONPATH=. python BipedRobot/evaluation/generalize_eval.py deploylong7mr17w 11 fric025

# Simulated robot-like line check (fitted servo, deadband, duty, IMU gravity bias)
PYTHONPATH=. python BipedRobot/evaluation/robotline_switch.py check deploylong7mr18bGcaps 11
PYTHONPATH=. python BipedRobot/evaluation/robotline_switch.py switch deploylong7mr18bGcaps 11 1,1,1 0,0,0

# Critic value bias diagnostic under training rollouts
PYTHONPATH=. python BipedRobot/evaluation/value_bias.py deploylong7mr17w 11 20 1,1,1 0.5,0.5,0.5 0,0,0

# Evaluate exported .npz hardware candidates (clean, slick, matte, and harsh gear-play lines)
python robot_runner/eval_real_candidates.py --dry
```

---

## 3. Running Commands: Tests & Verification

```bash
# Run full pytest suite from repository root
pytest -q

# Run the full test suite plus the fast/train.py default-path parameter digest check
PY=python bash BipedRobot/tests/run_all_tests.sh
```

---

## 4. Running Commands: Training Policies

```bash
cd BipedRobot

# Train the main rolling-window SAC + Hindsight Budget Relabeling policy (7M steps, full realism)
python fast/train.py \
  --config config/v2_deploy_budget_alpha30_r17w_fit.yaml \
  --exp_name fast_deploylong7mr17w_custom \
  --seed 11 \
  --total_steps 7000000 \
  --realism full \
  --actor_hide achieved,levels \
  --difficulty_ramp 0.4 \
  --layer_norm --avg_q --ema_tau 0.002 --asym --mirror --plain_ckpt --save_critic

# Anchored fine-tuning for hardware robustness (warm-started from pre-finetune checkpoint)
python fast/train.py \
  --config config/v2_deploy_budget_alpha30_r18bGRftW90_fit.yaml \
  --exp_name fast_deploylong7mr18bGRcapsft_custom \
  --seed 13 \
  --total_steps 2400000 \
  --realism full \
  --actor_hide achieved,levels \
  --init_from ../robot_runner/policies/init_walker_main_eq.pt \
  --anchor 2.0 \
  --caps_t 0.1 --caps_s 0.01 \
  --layer_norm --avg_q --ema_tau 0.002 --asym --mirror --plain_ckpt --save_critic

# Train budgets-off PPO baseline
python fast/train_ppo.py \
  --config config/v2_deploy_cmd.yaml \
  --exp_name fast_ppolong7mc17plain_custom \
  --seed 11 \
  --total_steps 7000000 \
  --realism full --match_sac_schedule
```

---

## 5. Running Commands: Exporting & Real-Robot Deployment (`robot_runner/`)

Exported NumPy-only policies (no PyTorch dependency on the Raspberry Pi) live in `robot_runner/policies/`:
- `policy_r18bGcaps_s11.npz` — Pre-finetuning initial hardware policy.
- `BEST_walker_main_real.npz` / `walker_main.npz` — Final fine-tuned hardware policy.
- `walker_cat.npz`, `walker_off.npz` — Hardware comparison baseline exports.

```bash
# Export any .pt checkpoint to portable .npz (workstation)
python robot_runner/export_policy.py \
  BipedRobot/checkpoints/fast_deploylong7mr18bGRcapsftA2W90_20261102_seed13/seed_13/sb3_her_final.pt \
  BipedRobot/runs/fast_deploylong7mr18bGRcapsftA2W90_20261102_seed13/seed_13/resolved_config.yaml \
  out_policy.npz

# Export open-loop simulator replay reference for on-robot verification
python robot_runner/export_replay.py \
  out_policy.npz \
  BipedRobot/checkpoints/fast_deploylong7mr18bGRcapsftA2W90_20261102_seed13/seed_13/sb3_her_final.pt \
  BipedRobot/runs/fast_deploylong7mr18bGRcapsftA2W90_20261102_seed13/seed_13/resolved_config.yaml \
  out_policy_replay.npz 0.1 10

# On Raspberry Pi: run pre-flight hardware sanity checks (robot hanging)
python3 robot_runner/robot_test.py all --biped-ws ~/biped_ws

# On Raspberry Pi: calibrate IMU mounting orientation
python3 robot_runner/run_policy.py robot_runner/policies/BEST_walker_main_real.npz --stage imu --biped-ws ~/biped_ws

# On Raspberry Pi: stage progression (hang -> supported -> free ground walk with mid-walk switch)
python3 robot_runner/run_policy.py robot_runner/policies/BEST_walker_main_real.npz \
  --stage hang --speed 0.1 --budget 1,1,1 --imu-mount x,y,z --biped-ws ~/biped_ws

python3 robot_runner/run_policy.py robot_runner/policies/BEST_walker_main_real.npz \
  --stage ground --speed 0.1 --budget 1,1,1 --budget-switch 15:0,0,0 \
  --seconds 45 --action-scale 0.9 --torque-limit 750 \
  --heading-source imu --hold-heading --hold-line \
  --clear-accel-cap --servo-accel 0 --imu-mount x,y,z --biped-ws ~/biped_ws

# Dry-run test of runner without hardware attached (synthetic/mocked sensors)
python3 robot_runner/run_policy.py robot_runner/policies/BEST_walker_main_real.npz \
  --stage hang --mock --yes --budget 1,1,1 --budget-switch 5:0,0,0 --seconds 10 --biped-ws .
```

> See [`robot_runner/README.md`](robot_runner/README.md) and [`robot_runner/MODEL_NAMES.md`](robot_runner/MODEL_NAMES.md) for detailed Pi setup, stage limits, and safety inter-locks.

---

## 6. Where Logs Are Stored

- **Visual walks & `evaluate_sim.py` logs:** saved under `sim_logs/` in the repository root (`sim_logs/watch_<arm>_s<seed>_<timestamp>/walk_log.csv` and `summary.json`, plus `sim_logs/<arm>_s<seed>.json`). Exact file paths are printed at the end of every run.
- **Paper comparison / 60-s evaluation logs:** saved under `BipedRobot/evaluation/<outdir>/` (default `compare/`, `compare_long60_sw/`, or the folder passed via `--outdir`).
- **Training logs & new checkpoints (`fast/train.py`, `fast/train_ppo.py`):** saved under `BipedRobot/runs/<exp_name>/seed_<seed>/` (`progress.csv`, `resolved_config.yaml`, `summary.json`) and `BipedRobot/checkpoints/<exp_name>/seed_<seed>/` (override via `--log_dir` / `--checkpoint_dir`).
- **Real-robot hardware logs (`robot_runner/run_policy.py`):** saved to `~/policy_run_<YYYYMMDD_HHMMSS>/` (`log.csv`, `meta.json`) on the Raspberry Pi unless `--out <folder>` is specified.
