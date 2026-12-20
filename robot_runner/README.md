# Biped robot, final package (29 Nov 2026)

This folder holds everything needed to run the budget-knob walker on the real robot. It replaces `robot_test_24nov`; that folder is left as it was.

**What is new**
- **New main policy, `walker_main`.** It was trained to stay stable at budget 1, which is where the 28 Nov robot runs fell.
  - In the simulator's strictest motor test (40 ms delay plus gear play), it stays up in 8 to 9 walks of 10 at budget 1. The old policy managed 1 in 10.
  - **It has not run on the real robot yet.** Everything about it comes from the simulator.
- **Start every walk at budget 0.** Budget 0 is the most stable setting for both policies (simulator: 10 of 10 for `walker_main`). Turn the knob up during the walk with `--budget-switch`.
  - A simulator test of the robot's own start (the 2-s action ramp) found the start is not the problem. The old policy is unstable at budget 1 however it gets there.
- **Straight walking at every knob.** The heading offset now follows the knob: `--heading-offset-by-knob`.
  - Use the simulator values below to start with, then set your own from three short calibration walks (Step 7).

> **Always give `--budget` and `--speed`.** Without them the runner uses budget 1 and 0.2 m/s, which is too loose and too fast for a first walk.

## The files

| File | What it is | sha256 starts with |
|---|---|---|
| `walker_main.npz` | **Use this first.** Final walker: robust at every knob, straight with per-knob offsets, feet 80 to 120 mm apart. It walks at its own pace, about 0.08 m/s, whatever `--speed` says, and does not stop when told 0 (simulator, 29 Nov). Give `--speed 0.1` as below. | `cbacb23c1e77` |
| `walker_main_replay.npz` | Its recorded joint targets, for the replay step | `7848437d8280` |
| `walker_backup.npz` | The policy you ran on 28 Nov. The knob works on it, but it falls at budget 1: keep it at 0 to 0.5 when walking freely. | `02a9057ee87f` |
| `walker_backup_replay.npz` | Its replay file | `3744241e7d90` |
| `run_policy.py` | Runs a policy at 50 Hz with safety stops. It is the 24 Nov runner plus `--heading-offset-by-knob`. Walks can last up to 60 s. | `07cabf087ccf` |
| `robot_test.py` | Servo and IMU code (unchanged) | `02021236fc50` |
| `temp_watch.py` | Watches servo temperature (unchanged) | `2e2a1bf66d47` |
| `robot_heading.py` | Workstation only: how far each run turned (gyro sum and IMU orientation) | `327bc3622134` |
| `MODEL_NAMES.md` | Which training run each walker comes from (the names used in the paper and the logs) | |

`run_policy.py` prints the policy's sha256 when it starts. Check it against this table.

## Simulator numbers behind the advice

The strict line is the simulator's hardest test: 40 ms delay plus 1.75 deg gear play, on the robot-fitted servo model. Each figure is walks upright out of 10.

| | `walker_main` | `walker_backup` |
|---|---|---|
| Upright, strict line, 20-s walks, at budget 1 / 0.5 / 0 | 8 / 8 / 10 | 1 / 3 / 10 |
| Upright, strict line, 30-s walks, robot-style start ramp, at budget 1 | 9 | 1 |
| Upright, strict line, start at budget 0, switch to 1 at 10 s | 8 | 0 |
| Upright, strict line, budget 0 throughout | 10 | 8 |
| Upright, robot-like line, 60-s walks (30 walks) | 30 of 30 | |
| Travel direction off straight with the per-knob offsets (worst walk, any knob) | 6.5 deg | |
| Foot gap, 1st to 99th percentile (robot-like line, 30-s walks, budget 1 or 0) | 82 to 108 mm | 79 to 105 mm |

## Before you start

- **Stopping drops the legs.** Ctrl-C, or any fault, turns the torque off at once. Keep one hand ready to catch the robot and one near the power switch.
- **It stops by itself** when:
  - a servo or the IMU stops answering;
  - a servo passes the heat limit;
  - the supply drops below 11.1 V;
  - the torso tilts more than 35 deg;
  - a joint ends up far from where it was told to go.
- **Battery:** start each session at 12.6 V. On 28 Nov, 8 runs stopped for low voltage.
- **Heat:** in a second terminal run `python3 temp_watch.py --seconds 900 --biped-ws ~/biped_ws/src/biped_ws`. Stop if any servo passes 60 C.
- **Point the robot first.** The heading counts from the moment a run starts, so point the robot the way it should walk before you press Enter.
- **Nothing else on the servos:** stop servo_bridge and check that no other `run_policy.py` is running.

## Step 0. Copy the folder to the Pi

From the workstation:

```bash
scp -r robot_runner/policies <pi-user>@<pi-host>:~/
```

From your own PC instead, copy it down and then up:

```bash
scp -r robot_runner <pi-user>@<pi-host>:~/
scp -r robot_final_29nov <pi-user>@<pi-host>:~/
```

Then, in every new Pi terminal:

```bash
cd ~/robot_final_29nov
W="--clear-accel-cap --servo-accel 0 --imu-mount x,y,z --biped-ws ~/biped_ws/src/biped_ws"
M="walker_main.npz --heading-source imu --heading-offset-by-knob 1:-3.8,0.5:-2.4,0:1.1"
```

`$M` is the main walker with its heading settings. **For the backup walker** use this `$M` instead (one offset, as on 28 Nov):

```bash
M="walker_backup.npz --heading-source imu --heading-offset-deg -4.7"
```

The replay step (Step 4) names its own files.

## Step 1. Dry run with pretend servos (nothing moves)

```bash
python3 run_policy.py $M --stage ground --mock --yes --seconds 5 --speed 0.1 --budget 0,0,0 --budget-switch 3:1,1,1 $W
```

Check four things:
- it prints the sha `cbacb23c1e77...`;
- it prints `Heading input: IMU orientation, offset by knob 1:-3.8,0.5:-2.4,0:1.1`;
- it says `budget 0,0,0, switching to 1,1,1 at 3 s`;
- it finishes without an error.

This runner option has only been tested on the workstation, so this dry run is its first check against your `biped_ws`.

## Step 2. Read back the servos (torque stays off)

```bash
python3 run_policy.py $M --stage readback $W
```

It should read P 32 and D 32 on all 12 servos. If not, stop and keep the output.

## Step 3. Hang test with the knob (feet off the ground, 20 s)

```bash
python3 run_policy.py $M --stage hang --action-scale 0.5 --seconds 20 --speed 0.1 --budget 0,0,0 --budget-switch 10:1,1,1 $W
```

Then run it once more with `--action-scale 1`. If a joint buzzes hard, stop.

## Step 4. Replay (harness on, feet on the floor, 10 s)

```bash
python3 run_policy.py walker_main.npz --stage replay --replay-file walker_main_replay.npz $W
```

This plays recorded joint targets with no feedback, so falling to one side is normal. It only checks that each joint follows.

## Step 5. Supported walk (harness on, feet on the floor, 15 s)

```bash
python3 run_policy.py $M --stage supported --torque-limit 700 --action-scale 0.5 --seconds 15 --speed 0.1 --budget 0,0,0 $W
```

If it walks the full 15 s, repeat with `--action-scale 0.7`, then with `--action-scale 1`.

## Step 6. Knob test, supported (the result the paper needs)

Use the largest action scale that walked in Step 5 (0.9 if it stumbles at 1). Run three times each way, five if battery and heat allow. Each run lasts 15 s and the knob turns at 7 s.

The harness makes starting at budget 1 safe here. Only free walks start at 0.

```bash
for i in 1 2 3; do python3 run_policy.py $M --stage supported --torque-limit 700 --action-scale 1 --seconds 15 --speed 0.1 --budget 1,1,1 --budget-switch 7:0,0,0 $W; done
for i in 1 2 3; do python3 run_policy.py $M --stage supported --torque-limit 700 --action-scale 1 --seconds 15 --speed 0.1 --budget 0,0,0 --budget-switch 7:1,1,1 $W; done
```

## Step 7. Free walks: calibrate straight walking (one walk per knob)

Do this only after Steps 5 and 6 completed. Lay a 2-m tape line on the floor, put the feet on its start facing along it, and film from behind. Do three 15-s walks with the knob fixed, budget 0 first:

```bash
python3 run_policy.py $M --stage ground --action-scale 1 --seconds 15 --speed 0.1 --budget 0,0,0 $W
python3 run_policy.py $M --stage ground --action-scale 1 --seconds 15 --speed 0.1 --budget 0.5,0.5,0.5 $W
python3 run_policy.py $M --stage ground --action-scale 1 --seconds 15 --speed 0.1 --budget 1,1,1 $W
```

After each walk, note:
- how far the middle of the feet ended from the tape line, in cm and which side;
- the IMU heading at the end. `robot_heading.py` prints it on the workstation; it is in degrees, left positive.

**Correcting a knob's number.** If the robot turned left by H deg, raise that knob's number by about 0.7 × H. If it turned right, lower it by the same amount.
- Example: at budget 0 it ends turned +6 deg (left). Change `0:1.1` to `0:5.3`.
- Put the new numbers into `M=...` and repeat that knob's walk once.
- Straight means within about 25 cm of the line and 15 deg of the start direction after 15 s.

Send me the three walks' folders and I will work out the numbers with you.

## Step 8. Free walk with the knob turned (the paper's result, robot walking freely)

Start at 0 and turn the knob up at 10 s, walking 30 s:

```bash
python3 run_policy.py $M --stage ground --action-scale 1 --seconds 30 --speed 0.1 --budget 0,0,0 --budget-switch 10:1,1,1 $W
```

Then the other way, only if the robot stayed up at budget 1 in Step 7:

```bash
python3 run_policy.py $M --stage ground --action-scale 1 --seconds 30 --speed 0.1 --budget 1,1,1 --budget-switch 10:0,0,0 $W
```

## Step 9. Long walk (60 s)

At the knob that walked best, with your calibrated numbers:

```bash
python3 run_policy.py $M --stage ground --action-scale 1 --seconds 60 --speed 0.1 --budget 0,0,0 $W
```

## After the runs

Each run writes a folder `~/policy_run_<date>_<time>/`, including runs that stop early. Copy them all to the workstation:

```bash
scp -r <pi-user>@<pi-host>:~/policy_run_* <logs>/robot_runs/
```

On the workstation:
- **How far each run turned:** `python robot_heading.py <logs>/robot_runs/policy_run_*`
- **The knob result** (shake before and after each switch) is measured from the same folders. I run that analysis.

## Every option of `run_policy.py`

| Option | What it does | Use here |
|---|---|---|
| `walker_main.npz` (first argument) | The policy file | `walker_main.npz`, or `walker_backup.npz` |
| `--stage` | `readback`: servo settings, no torque. `hang`: feet in the air, torque limit 500, 20 s max. `supported`: harness, limit 700, 60 s max. `ground`: free walk, limit 1000, 60 s max. `replay`: recorded targets. `imu`, `poses`, `delay`: hardware checks. | as in each step |
| `--speed` | Forward command in m/s, at most 0.3. **Default 0.2: always give it.** The walkers barely respond to it: `walker_main` walks at about 0.075 to 0.08 m/s at any command from 0 to 0.15. | `0.1` |
| `--budget` | The knob: three numbers, flight, slip and shake, each from 0 (tightest) to 1 (loosest). **Default 1,1,1: always give it.** | `0,0,0` to start |
| `--budget-switch` | `SECONDS:u1,u2,u3` turns the knob during the run, e.g. `10:1,1,1` | Steps 3, 6, 8 |
| `--seconds` | Run length, up to the stage's maximum | 15 to 60 |
| `--action-scale` | Shrinks the policy's movements (at most 1) | 0.5, 0.7, then 1 |
| `--ramp-s` | The movements grow from zero over this time at the start (default 2 s) | leave at 2 |
| `--torque-limit` | Servo torque limit, 100 to 1000, in place of the stage's | `700` supported |
| `--heading-source` | `imu`: heading from the IMU orientation (does not drift). `gyro` (default): summed gyro. | `imu` |
| `--heading-offset-by-knob` | The heading offset follows the knob: `u:deg` pairs, straight-line between them | main walker |
| `--heading-offset-deg` | One heading offset for every knob. Do not combine with the option above. | backup walker, `-4.7` |
| `--heading-input` | `sum` (default), `zero`, `auto`. Do not use `zero`: the robot curves about 94 deg in 15 s. | leave out |
| `--hold-heading` | Older steering-back option | leave out |
| `--turn` | Turn command; these walkers never learned it | leave out |
| `--replay-file` | Recorded targets for `--stage replay` | Step 4 |
| `--clear-accel-cap`, `--servo-accel 0` | Clear the servos' acceleration cap for this power-up (it returns after a power cycle). Needed: the walkers were trained without it. | in `$W` |
| `--imu-mount` | Which sensor axes point forward, left and up | `x,y,z` in `$W` |
| `--biped-ws` | Where your `biped_ws` code is | in `$W` |
| `--mock`, `--yes` | Pretend servos, and answer yes to every question (only together with `--mock`) | Step 1 |
| `--out` | Results folder (default: a new folder in your home) | leave out |
| `--min-volts` | Stop below this supply voltage (default 11.1) | leave out |
| `--servo-speed`, `--servo-p`, `--servo-d`, `--expect-pid`, `--allow-accel-cap`, `--port`, `--baud`, `--calibration`, `--hardware-config`, `--servos-config` | Servo and hardware settings | leave out |

## If something goes wrong

- **Falls within the first 2 s:** keep the folder; it shows whether the gravity sensor reads tilted.
- **Shakes or falls once the knob reaches 1:** go back to budget 0 or 0.5 for free walks. In the simulator `walker_main` still falls at budget 1 in 1 to 2 walks of 10 on the strict line.
- **Shivers, buzzes or overheats:** stop, and try `walker_backup` at Step 3.
- **Walks but drifts:** calibrate that knob's heading number (Step 7).

Turning is not in this package. In the simulator the walker turns smoothly when its heading target is moved slowly, up to 0.2 rad/s on all five seeds. The runner does not offer that yet, and it has not been tried on the robot.
