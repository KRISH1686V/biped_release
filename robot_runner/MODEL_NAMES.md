# Model names

The robot files have plain names. This page maps them to the training-run names that appear in the logs, `WORKING_RULES.md` and the checkpoints.

| Plain name | Training-run name | Seed | sha256 starts with | Checkpoint on the workstation |
|---|---|---|---|---|
| `walker_main` | `r18bGRcapsftA2W90` | 13 | `cbacb23c1e77` | `checkpoints/fast_deploylong7mr18bGRcapsftA2W90_20261102_seed13/seed_13/sb3_her_final.pt` |
| `walker_backup` | `r18bGcaps` | 11 | `02a9057ee87f` | `checkpoints/fast_deploylong7mr18bGcaps_20261102_seed11/seed_11/sb3_her_final.pt` |

The checkpoint paths start in `BipedRobot/`. Each `.npz` was exported from that checkpoint, and the replay file next to it holds the walker's simulated joint targets at 0.1 m/s.

## How to read a training-run name

Each part adds one change to the recipe on its left.

| Part | Meaning |
|---|---|
| `r18b` | Hardware recipe, round 18b: the servo model fitted to the real servos, a sensor-tilt error, weaker servos, a 0 to 40 ms delay, and budgets ranged to what a walk spends on that servo |
| `G` | The heading input (how far the robot has turned since the start) and the straight-walking reward are kept outside the budget gate. The knob then cannot switch off straight walking. |
| `caps` | A smoothness loss on the policy (smoother joint commands) |
| `R` | The motors as measured on 26 Nov: gear play 1.0 to 2.5 deg inside the control loop, and servo strength 60 to 100% |
| `ft` | Fine-tuned from `walker_backup` instead of trained from scratch (round 28) |
| `A2` | An anchor of weight 2: during fine-tuning the policy is held near the policy it started from, so it keeps the gait it had (round 29) |
| `W90` | The foot-spacing band starts at 90 mm instead of 85 mm, so the feet stay further apart (round 30) |

So `walker_main` = `walker_backup`'s recipe, plus the measured motors, fine-tuned from `walker_backup`, held near its gait, with the feet kept 90 mm or more apart.

## Why these two

- **`walker_main`:**
  - It is the only seed of round 30 that met every pre-registered rule, including the stricter straight-walking check (A3).
  - It is the most robust in the simulator at budget 1, the setting where `walker_backup` falls on the robot.
- **`walker_backup`:**
  - It is the policy run on the robot on 28 Nov. The knob result on the robot (shake lower after turning 1 to 0 in 8 of 9 counted runs) comes from it.
  - Keep it at budget 0 to 0.5 for free walks.

The earlier robot files (`policy_r18bH_s11`, `policy_r18bG_s13`, `policy_r18b_s15`, `policy_r18ccaps_s12`, `policy_r18b_s14`) stay in `robot_test_24nov` and are not needed any more.
