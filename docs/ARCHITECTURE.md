# Architecture

How the code is organised, what each part does, and which parts you replace when you move to a real robot or to
another human-motion forecaster.

Comments in the code often cite internal decision records such as `53/QĐ-DL §6`, `07/QĐ-HL D` or `28/QĐ-KT`.
These are the project's own design notes and are not published. The text next to each citation states the rule
itself, so the code can be read without them.

## 1. Data flow

```text
 scenario (scene + scripted person)          ──►  intent_policy/scenarios/<task>.py, intent_policy/sim/
        │ human joints, 20 Hz
        ▼
 forecaster (ManiCast, frozen)               ──►  intent_policy/shared/manicast_adapter.py, pif/forecast.py
        │ observation.human_forecast (10 × 6 × 3), observation.forecast_valid
        ▼
 expert (scripted, collection only)          ──►  intent_policy/experts/<task>_expert.py
        │ action + event log
        ▼
 LeRobot dataset (fixed schema)              ──►  intent_policy/data/, tools/collect.py, tools/build_train_set.py
        │
        ▼
 training (ACT + forecast tokens, DG, AM)    ──►  tools/train_policy.py, intent_policy/policies/
        │ checkpoint
        ▼
 closed-loop evaluation / live demo          ──►  intent_policy/envs/hrc_env.py, intent_policy/eval/runner.py,
                                                  tools/eval_policy.py, tools/demo_live.py
        │ episodes.jsonl
        ▼
 metrics and tables                          ──►  intent_policy/benchmark/metrics.py, tools/benchmark_report.py,
                                                  tools/std_report.py
```

## 2. Interfaces

These four contracts connect the parts. Keep them unchanged and everything downstream works as before.

### 2.1 Observation (policy input), 20 Hz

Defined in `intent_policy/data/dataset_schema.py`. The policy sees exactly these features:

| Key | Shape | Meaning |
|---|---|---|
| `observation.images.<cam>` | 3 × 256 × 256 | RGB cameras `front_oblique`, `overhead_oblique`, `wrist` (poses in `configs/hrc/station.yaml`) |
| `observation.state` | 13 | UR3e joint positions (6, rad), joint velocities (6, rad/s), gripper opening (1, m) |
| `observation.human_forecast` | 180 = 10 × 6 × 3 | Forecast positions of 6 joints (order `JOINTS`: l/r shoulder, l/r elbow, l/r wrist) at 0.1 … 1.0 s ahead, **world frame**, metres; zeros when invalid |
| `observation.forecast_valid` | 1 | 1 if the forecast is valid, 0 otherwise |

No ground-truth future, target label or task id is a policy input.

### 2.2 Action (policy output)

`action` (7) = joint position targets of the 6 UR3e joints (rad) + gripper command (m), sent to the servo at each
tick. The policy predicts a chunk of 40 actions (`chunk_size`) and executes `n_action_steps` of them before it
predicts again.

### 2.3 Forecaster

`intent_policy/shared/manicast_adapter.py` keeps the last 9 frames (0.4 s) of the 6 joints and calls the forecaster
each tick. The forecaster returns world positions for 10 horizons and a validity flag. The ManiCast wrapper is
`pif/forecast.py`. Its checkpoint and settings are in `configs/pif/pif.yaml` (`checkpoint_path`).

### 2.4 Event log (needed only for DG)

Each episode in the dataset has metadata at `meta/hrc_episodes.jsonl`, with `events: [{event, t, ...}]` written by
the expert (for example `human_motion_onset`, `forecast_commit`, `human_intention_change`). DG uses these to find
the **decision windows** (`intent_policy/policies/decision_windows.py`). The window definitions are in the policy
config under `decision_loss.event_windows`.

## 3. Policy

`intent_policy/policies/hri_act/modeling_hri_act.py` contains `HRIACTPolicy`, a subclass of LeRobot's `ACTPolicy`.
With `use_forecast: true` the network is `IntentACT` (`intent_policy/policies/intent_act.py`): the ACT encoder gets
extra tokens from the forecast.

Forecast tokens (`intent_policy/policies/forecast_token.py`, `StructuredForecastEncoder`):

1. Normalise forecast positions with per-axis mean / std taken from the training set.
2. Compute the robot TCP by UR3e forward kinematics of `observation.state`. The FK chain is stored in the config,
   so a saved model needs no repo file.
3. For every (horizon, joint) pair, build 10 features: position (3), position relative to the TCP (3), velocity
   along the horizon (3), validity flag (1).
4. Project each of the 60 tokens to `dim_model`, adding horizon and joint embeddings. With `forecast_n_layers: 0`
   no extra transformer layers run before ACT.

Training mechanisms (`tools/train_policy.py`, keys under `decision_loss` in the policy config):

| Key | Mechanism |
|---|---|
| `non_decision_forecast_drop` | **DG**: outside the decision windows, mask the forecast with this probability (forecast set to zeros, valid = 0) |
| `decision_forecast_drop` | Same, inside the windows (0 in the final model) |
| `idle_sample_weight`, `idle_vel_thresh`, `idle_act_thresh` | **AM**: idle frames outside the decision windows (joint speed below `idle_vel_thresh`, action ≈ current state within `idle_act_thresh`) get this sampling weight; the total weight of each task is kept |

Final model config: `configs/policy/ablation_scratch_1213/full.yaml` (from scratch) and
`configs/policy/ia_act_dg_active.yaml` (fine-tuning). Training hyper-parameters: `configs/policy/train_m0m1.yaml`.
Baselines: `configs/policy/m0.yaml` (R-ACT, reactive data, no forecast), `configs/policy/m1_noh.yaml` (A-ACT,
anticipating data, no forecast).

Older options still in the code but not used by the final models: `use_intent` (intent tokens:
`intent_encoder.py`, `intent_encoder_v32.py`, `intent_fusion.py`, `intent/contract.py`) and `action_mode: restricted`
(9 motor primitives: `restricted_action_head.py`, `sim/restricted_action.py`).

## 4. Simulation-only and reusable parts

| Part | Files | On a real robot |
|---|---|---|
| Scene, robot model, rendering | `intent_policy/sim/`, `assets/`, `configs/scene/`, `configs/robot.yaml` | Replace with the real robot driver and cameras |
| Scripted person and tasks | `intent_policy/scenarios/`, `intent_policy/sim/human_*.py`, `configs/human_motion/` | Replace with the real person; keep the task definitions as a reference |
| Experts | `intent_policy/experts/`, `intent_policy/shared/{cartesian_controller,forecast_planner,predictive_avoidance}.py` | Demonstrations come from teleoperation; experts are not needed |
| Physics checks, events, scoring | `intent_policy/shared/{physics_validator,events}.py`, `intent_policy/benchmark/` | Sim scoring only; metric formulas in `benchmark/metrics.py` can be reused on logged real episodes |
| N5 / N7 robustness tests | `intent_policy/shared/forecast_fault.py`, `intent_policy/intent/forecast_fault.py` | Optional: inject forecast faults on real data |
| Forecaster adapter | `intent_policy/shared/manicast_adapter.py`, `pif/` | Replace with the new forecaster (section 5) |
| Dataset schema and recorder | `intent_policy/data/` | **Reuse**: record real episodes with the same keys |
| Policy and training | `intent_policy/policies/`, `tools/train_policy.py`, `configs/policy/` | **Reuse** unchanged |
| Closed-loop runner | `intent_policy/eval/runner.py` (`load_policy`, `to_policy_batch`) | **Reuse** to load a checkpoint and map observations; replace the env |

## 5. Using another forecaster

The policy only needs `observation.human_forecast` and `observation.forecast_valid` in each frame.

1. Produce world-frame positions in the shape (horizons, joints, 3) and a validity flag. Put the joints in the order
   of `JOINTS` in `intent_policy/shared/sim_env.py`, or define your own order and use it everywhere.
2. If the horizon count, joint count or step differs from 10 / 6 / 0.1 s, change `forecast_horizons`,
   `forecast_joints` and `forecast_dt_s` in the policy config, `intent.horizons_s` in `configs/hrc/station.yaml`, and
   `HORIZONS` / `HISTORY` in `intent_policy/data/dataset_schema.py`. `observation.human_forecast` then has horizons × joints × 3 values.
3. Record the forecast that was available at each tick, not a future ground truth.
4. The position mean / std are recomputed from the new training set (`forecast_position_stats`) when training
   starts.
5. The robot base pose used for TCP forward kinematics comes from `configs/hrc/station.yaml` (`robot_base_xy`,
   `robot_base_yaw_deg`). Set it to the real robot pose in the same world frame as the forecast.

## 6. Training on your own data

1. Record a LeRobot dataset with the keys of section 2.1 and the action of section 2.2. `intent_policy/data/lerobot_recorder.py` shows how.
2. To use DG, write an event log per episode (section 2.4) and edit `decision_loss.event_windows` for your event
   names. Without events, set `non_decision_forecast_drop` to the same value as `decision_forecast_drop` (uniform
   forecast dropout).
3. AM needs only `observation.state` and `action`. Without an event log every frame counts as outside the windows.
4. Train: `./run.sh -m tools.train_policy --policy-config <policy.yaml> --train-config configs/policy/train_m0m1.yaml ...`
   (see `--help`).

## 7. Tools

| Tool | Use |
|---|---|
| `tools/collect.py` | Collect sim demonstrations (both expert modes) as LeRobot datasets |
| `tools/preview.py`, `tools/replay_episode.py` | Watch / replay one episode |
| `tools/validate_dataset.py`, `tools/check_train_data.py`, `tools/seed_gate.py` | Dataset checks |
| `tools/build_train_set.py`, `tools/merge_dagger_ds10.py` | Build the training sets, merge DAgger rounds |
| `tools/dagger_collect.py`, `tools/stage_monitor.py` | DAgger-style collection: policy drives, expert takes over when stuck |
| `tools/train_policy.py`, `tools/train_checkpoint_io.py`, `tools/sync_train_run.py`, `tools/check_smoke.py` | Training and checkpoints |
| `tools/eval_policy.py` | Closed-loop evaluation in sim |
| `tools/benchmark_report.py`, `tools/std_report.py`, `tools/std_stop_rule.py`, `tools/expert_timing.py`, `tools/rescore_dataset.py` | Metrics and result tables |
| `tools/decision_weights.py` | Per-frame loss study around decision windows |
| `tools/demo_live.py`, `scripts/demo_9task.sh` | Live demo in the MuJoCo viewer |
| `workstation/rent/` | Shell scripts for rented GPU pods: environment, collection, training, evaluation |
