# IA-ACT: intent-aware ACT for human–robot collaboration (UR3e, MuJoCo)

A UR3e robot works with a simulated person on a tabletop. An ACT policy ([LeRobot](https://github.com/huggingface/lerobot))
receives a forecast of the person's upper-body motion ([ManiCast](https://github.com/portal-cornell/manicast)) as extra
input, so it can act **ahead of** the person instead of only reacting. Two training mechanisms make the policy use the
forecast in the right way:

- **DG, decision-gated forecast dropout**: outside the decision windows the forecast is randomly masked, so the policy
  still works when the forecast is missing.
- **AM, active-motion sampling**: idle frames are down-weighted, so the policy learns more from the segments where
  something moves.

The benchmark has 9 tasks in 3 interaction roles: instructor (I1–I3), collaborator (C1–C3) and co-worker (W1–W3).

What each part of the code does, the data interfaces, and what to replace for a real robot or another forecaster:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

Vietnamese documentation: [docs/README_vi.md](docs/README_vi.md), test and demo guide
[docs/HUONG_DAN_KIEM_TRA.md](docs/HUONG_DAN_KIEM_TRA.md).

## Setup

Requirements: Linux, Python 3.12, an EGL-capable GPU driver for off-screen rendering.

```bash
git clone https://github.com/hungne121/intent_policy.git
cd intent_policy
pip install -e ".[dev]"
# LeRobot at the exact commit used for all runs
pip install --no-deps "lerobot @ git+https://github.com/huggingface/lerobot.git@64b23178d5348609c266250d3e1f511eba4c33ff"
# ManiCast code + checkpoints (branch `release`) in third_party/
git clone -b release https://github.com/portal-cornell/manicast.git third_party/manicast
```

The full package list of the reference environment is in `workstation/env/ur_bullet312.txt`.

`./run.sh` is the entry point for every command. It sets `PYTHONPATH` (repo root and an optional local `.deps/`),
`MUJOCO_GL=egl` and the cache folder, then runs Python from `$INTENT_PYTHON`, the conda env `ur_bullet312` if it
exists, or `python3`.

Datasets, checkpoints and results live in `outputs/` and are not part of the repository. The demo expects the
checkpoints listed in `configs/demo_models.yaml` under `outputs/official/models/`.

## Usage

```bash
bash scripts/demo_9task.sh          # run the 9 tasks one after another
bash scripts/demo_9task.sh C2       # one task: SPACE to start, Q to quit

./run.sh -m tools.collect ...                       # collect expert demonstrations
./run.sh -m tools.build_train_set ...               # build the LeRobot training set
./run.sh -m tools.train_policy --policy-config configs/policy/ablation_scratch_1213/full.yaml \
    --train-config configs/policy/train_m0m1.yaml ...
./run.sh -m tools.eval_policy --checkpoint outputs/official/models/IA-ACT_R3A --tasks I2 \
    --seeds 300860 300861 --out outputs/tmp_eval
./run.sh -m tools.std_report                        # rebuild the result tables
```

The collection, build, training and evaluation tools print their options with `--help`. Scripts for rented GPU machines (RunPod) are in `workstation/rent/`.

## Code map

Order of the pipeline: environment → forecast → policy → training → evaluation.

| Part | File | Content |
|---|---|---|
| Environment | `intent_policy/envs/hrc_env.py` | `HRCEnv` (gym): 3 RGB cameras 256 × 256, 13-D state, forecast; 20 Hz step |
| Scene and person | `intent_policy/sim/`, `intent_policy/scenarios/<task>.py` | MuJoCo scene, human motion, per-task scenario |
| Experts | `intent_policy/experts/<task>_expert.py` | Demonstration experts: reactive (`observed`) and anticipating (`forecast`) |
| Human forecast | `intent_policy/intent/manicast_intent.py`, `pif/` | Online ManiCast: 6 upper-body joints, 10 steps, up to 1 s |
| Forecast faults (N5) | `intent_policy/intent/forecast_fault.py` | Corrupt the wrist forecast during evaluation |
| Forecast tokens | `intent_policy/policies/forecast_token.py` | `StructuredForecastEncoder`: 60 tokens × 10 features |
| Policy | `intent_policy/policies/hri_act/modeling_hri_act.py` | `HRIACTPolicy`: ACT with forecast tokens in the encoder |
| Decision windows | `intent_policy/policies/decision_windows.py` | `decision_mask` from the expert's event log |
| Training, DG, AM | `tools/train_policy.py` | DG: `non_decision_forecast_drop`; AM: `idle_sample_weight` |
| Model configs | `configs/policy/` | `m0.yaml` (R-ACT), `m1_noh.yaml` (A-ACT), `ablation_scratch_1213/*.yaml` (Base, +DG, +AM, Uniform+AM, Full) |
| Evaluation | `tools/eval_policy.py`, `intent_policy/eval/runner.py` | Closed loop; conditions N1, masked forecast, N5, N6, N7 |
| Metrics | `intent_policy/benchmark/metrics.py` | CSR, OC, CT, TSync, Rsp, DSR, HCS, CFR |
| Reports | `tools/std_report.py`, `tools/std_stop_rule.py`, `tools/expert_timing.py` | Paired tests (McNemar, Wilcoxon) and result tables |
| Live demo | `tools/demo_live.py` | Open the MuJoCo viewer and run a policy in real time |

```text
intent_policy/  main package (envs, sim, scenarios, experts, intent, policies, benchmark, eval, data, shared)
pif/            ManiCast forecaster wrapper
tools/          collection, training-set build, training, evaluation, reports, demo
configs/        scene, task, policy, training and demo-model configs
scripts/        demo_9task.sh
workstation/    scripts for rented GPU pods
assets/         robot, human and object models (see the licence and NOTICE files inside)
tests/          pytest
docs/           user guides and references
```

## Development

```bash
./run.sh -m pytest tests -q
ruff check . && ruff format --check .
```

## Third-party code and assets

- LeRobot (Apache-2.0), ManiCast (see its repository), MuJoCo (Apache-2.0).
- Household objects from Google Scanned Objects (CC BY 4.0), see `assets/gso/SOURCE.md`.
- Human body assets derived from HY-Motion 1.0, see `assets/human/LICENSE_HY-Motion-1.0.txt` and `assets/human/NOTICE.txt`.
- Sources and how far each one was checked: [docs/references.md](docs/references.md).

## License

MIT, see [LICENSE](LICENSE). Third-party assets keep their own licences.
