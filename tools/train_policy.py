"""Step-2 training entry for M0 / M1-noH / M1 (07/QĐ-HL C, D, F, G, H; 03/TTr-HL).

Why not `lerobot-train`: its data loader always uses LeRobot's EpisodeAwareSampler (lerobot/scripts/lerobot_train.py,
no sampler hook), and 03/TTr-HL #3 needs task-balanced sampling; 07/QĐ-HL H also needs the loss per task / variant.
Everything else is LeRobot's: LeRobotDataset (+ delta_timestamps -> action chunk and action_is_pad: chunks never
cross an episode end), dataset_to_policy_features, the ACT pre/post-processors (normalisation from the train split's
stats.json, recomputed by tools/build_train_set.py), ACTPolicy.forward (masked L1 + kl_weight x KL, 07/QĐ-HL F),
the ACT optimizer preset (AdamW, backbone lr group, no scheduler) and LeRobot's grad-clip default.

Sampling (03/TTr-HL #3): frame weights 1 / (frames of the task) x optional group weight, drawn with replacement, so
every task carries the same total weight; N1 / N5 / N6 keep their natural ratio unless `group_weights` is set.
Validation: L1 with z = 0 (ACT inference) over the val split every `val_every` steps; the lowest val L1 is
checkpoints/best (07/QĐ-HL H: chosen on val, never on test). Saved per run: run_meta.json (model config, training
config, action definition, normalisation + forecast statistics, seeds, parameter counts, git commit), manifest.jsonl
(the train + val episodes), train_log.jsonl / val_log.jsonl, curves.png.

    ./run.sh -m tools.train_policy --policy-config configs/policy/m1.yaml --train-set <build_train_set out> \
        --output-dir outputs/train_step2/<run>/M1 [--steps N] [--batch-size B] [--num-workers W] [--device cuda]
"""

import argparse
import json
import platform
import random
import shutil
import signal
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

from tools.train_checkpoint_io import publish_checkpoint, verify_checkpoint

ROOT = Path(__file__).resolve().parents[1]
ACTION_DEFINITION = (
    'action (7): joint position targets of the 6 UR3e joints [rad] (shoulder_pan, shoulder_lift, elbow, '
    'wrist_1, wrist_2, wrist_3) + gripper command [m], exactly as sent to the servo at that 20 Hz tick '
    '(intent_policy/data/dataset_schema.py); chunk = the next chunk_size ticks, padded + masked past '
    'the episode end'
)


def git_commit() -> str:
    try:
        sha = subprocess.run(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
        return sha + ('-dirty' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def build_config(policy_yaml: dict, meta, device: str):
    from lerobot.configs.types import FeatureType
    from lerobot.utils.feature_utils import dataset_to_policy_features

    from intent_policy.policies.forecast_token import ur3e_tcp_chain
    from intent_policy.policies.hri_act import HRIACTConfig

    feats = dataset_to_policy_features(meta.features)
    cams = [f'observation.images.{c}' for c in policy_yaml['train_data']['cameras']]
    missing = [k for k in cams + ['observation.state', 'action'] if k not in feats]
    if missing:
        raise KeyError(f'dataset lacks {missing}')
    inputs = {k: feats[k] for k in cams}  # camera order = config order
    inputs['observation.state'] = feats['observation.state']
    assert all(feats[k].type is FeatureType.VISUAL for k in cams)
    kwargs = {k: v for k, v in policy_yaml.items() if k not in ('type', 'train_data', 'diagnostics')}
    if kwargs.get('use_forecast'):
        for k in (kwargs['forecast_key'], kwargs['forecast_valid_key']):
            if k not in meta.features:
                raise KeyError(f'dataset lacks {k}')
        kwargs['forecast_fk_chain'] = ur3e_tcp_chain()
    return HRIACTConfig(
        input_features=inputs, output_features={'action': feats['action']}, device=device, push_to_hub=False, **kwargs
    )


def frame_weights(
    ep_index: np.ndarray, ep_meta: dict, mode: str, group_weights: dict | None, mix: dict | None = None
) -> np.ndarray:
    """Per-frame sampling weights; task_balanced: each task's frames sum to the same total (03/TTr-HL #3).
    mode 'mix' (37/QĐ-HL, fine-tune E0-E2m): frames of the group `mix.new_group` get total mass `mix.new_fraction`, split equally
    between their `corrective_cell`s (uniform within a cell); every other frame is task_balanced and gets the rest. Without new
    frames (E0) it is plain task_balanced."""
    task = np.array([ep_meta[int(e)]['task_name'] for e in ep_index])
    w = np.ones(len(ep_index))
    new = np.zeros(len(ep_index), bool)
    if mode == 'mix':
        new = np.array([ep_meta[int(e)]['group'] for e in ep_index]) == mix['new_group']
    if mode in ('task_balanced', 'mix'):
        for t in np.unique(task):
            m = (task == t) & ~new  # mix: the original frames only
            if m.any():
                w[m] = 1.0 / m.sum()
    elif mode != 'uniform':
        raise ValueError(f'sampling {mode!r}')
    if mode == 'mix':
        w = np.where(new, 0.0, w)
        if new.any():
            f = float(mix['new_fraction'])
            w = w / w.sum() * (1.0 - f)
            cell = np.array([str(ep_meta[int(e)].get('corrective_cell')) for e in ep_index])
            cells = np.unique(cell[new])
            for c in cells:
                m = new & (cell == c)
                w[m] = f / len(cells) / m.sum()
    if group_weights:
        g = np.array([ep_meta[int(e)]['group'] for e in ep_index])
        w *= np.array([float(group_weights.get(x, 1.0)) for x in g])
    return w / w.sum()


class Groups:
    """Running per-task / per-variant sums of the per-sample L1."""

    def __init__(self, ep_meta):
        self.ep_meta, self.s, self.n = ep_meta, defaultdict(float), defaultdict(int)

    def add(self, episodes, per):
        for e, v in zip(episodes.tolist(), per.tolist()):
            m = self.ep_meta[int(e)]
            for key in (
                f'task/{m["task_name"]}',
                f'variant/{m["task_name"]}/{m["task_variant"]}',
                f'group/{m["group"]}',
            ):
                self.s[key] += v
                self.n[key] += 1

    def result(self, prefix):
        out = {f'{prefix}l1/{k}': self.s[k] / self.n[k] for k in sorted(self.s)}
        self.s, self.n = defaultdict(float), defaultdict(int)
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy-config', required=True)
    p.add_argument('--train-config', default='configs/policy/train_m0m1.yaml')
    p.add_argument('--train-set', type=Path, required=True, help='tools/build_train_set.py output')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--steps', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--num-workers', type=int)
    p.add_argument('--seed', type=int)
    p.add_argument('--val-every', type=int)
    p.add_argument('--save-every', type=int)
    p.add_argument('--log-every', type=int)
    p.add_argument('--diag-every', type=int, help='M*: override diagnostics.every_steps (smoke test)')
    p.add_argument('--val-max-batches', type=int)
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--video-backend', default=None, help='torchcodec | pyav (LeRobot default if unset)')
    p.add_argument(
        '--init-from',
        type=Path,
        default=None,
        help='37/QĐ-HL fine-tune: pretrained_model folder; weights, normalisation and forecast statistics are those of the checkpoint (not recomputed)',
    )
    p.add_argument(
        '--lr', type=float, default=None, help='fine-tune learning rate; the backbone lr keeps the recipe ratio (0.1)'
    )
    p.add_argument('--lr-backbone', type=float, default=None, help='override vision backbone lr explicitly')
    p.add_argument(
        '--lr-schedule',
        default='constant',
        choices=['constant', 'cosine', 'cosine_ratio'],
        help='LR schedule. cosine: CosineAnnealingLR with ONE eta_min = 0.1 x backbone lr for every group (old runs); '
        'cosine_ratio (KT-27 / 12/12): every group decays by cosine to --lr-final-ratio x its own start lr',
    )
    p.add_argument(
        '--lr-final-ratio', type=float, default=0.1, help='cosine_ratio: final lr / start lr (1e-4 -> 1e-5 = 0.1)'
    )
    p.add_argument(
        '--keep-episodes',
        type=Path,
        default=None,
        help='28/QĐ-KT sửa đổi 9: JSON {"<dataset>": {"train": [...], "val": [...]}}; only these episode_index rows are '
        'sampled / validated (normalisation stats stay those of the whole train split)',
    )
    p.add_argument('--resume', action='store_true', help='continue from the newest numbered checkpoint in --output-dir')
    a = p.parse_args()

    import lerobot
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    from intent_policy.policies.forecast_token import forecast_position_stats
    from intent_policy.policies.hri_act import HRIACTPolicy, make_hri_act_pre_post_processors

    if a.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but unavailable; refusing to fall back to the CPU')
    pol_yaml = yaml.safe_load((ROOT / a.policy_config).read_text())
    tr = yaml.safe_load((ROOT / a.train_config).read_text())
    for k in (
        'steps',
        'batch_size',
        'num_workers',
        'seed',
        'val_every',
        'save_every',
        'log_every',
        'val_max_batches',
        'amp',
    ):
        if getattr(a, k) is not None:
            tr[k] = getattr(a, k)
    tr['amp'] = bool(tr['amp']) and a.device == 'cuda'
    seed = int(tr['seed'])
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    dname = pol_yaml['train_data']['dataset']
    train_root, val_root = a.train_set / dname / 'train', a.train_set / dname / 'val'
    if not (train_root / 'meta/stats_source.json').exists():
        raise SystemExit(
            f'{train_root}: no meta/stats_source.json (stats not recomputed from train: run tools/build_train_set.py)'
        )
    meta = LeRobotDatasetMetadata(f'local/{dname}_train', root=train_root)
    cfg = build_config(pol_yaml, meta, a.device)
    delta = {'action': [i / meta.fps for i in range(cfg.chunk_size)]}
    kw = dict(delta_timestamps=delta, **({'video_backend': a.video_backend} if a.video_backend else {}))
    train_ds = LeRobotDataset(f'local/{dname}_train', root=train_root, **kw)
    val_ds = (
        LeRobotDataset(f'local/{dname}_val', root=val_root, **kw) if (val_root / 'meta/info.json').exists() else None
    )
    tr_meta = {m['episode_index']: m for m in read_jsonl(train_root / 'meta/hrc_episodes.jsonl')}
    va_meta = {m['episode_index']: m for m in read_jsonl(val_root / 'meta/hrc_episodes.jsonl')} if val_ds else {}
    missing_val = {m['task_name'] for m in tr_meta.values()} - {m['task_name'] for m in va_meta.values()}
    if missing_val:
        raise SystemExit(f'validation lacks training tasks: {sorted(missing_val)}')

    policy = HRIACTPolicy(cfg).to(a.device)
    # M* (19/QĐ-HL): decision-window mask per dataset row (sidecar events), diagnostics + stop rule from the policy yaml
    from intent_policy.policies.decision_windows import decision_mask

    dl_on = bool(cfg.decision_loss and cfg.decision_loss.get('enabled'))
    diag_cfg = pol_yaml.get('diagnostics')
    masks, mask_share = {}, {}
    if dl_on or diag_cfg:
        for nm, ds, em in (('train', train_ds, tr_meta), ('val', val_ds, va_meta)):
            if ds is None:
                continue
            c = ds.hf_dataset.with_format('numpy', columns=['index', 'episode_index', 'timestamp'])
            idx, epi, ts = (np.asarray(c[k]).reshape(-1) for k in ('index', 'episode_index', 'timestamp'))
            m, mask_share[nm] = decision_mask(epi, ts, em, cfg.decision_loss['event_windows'])
            full = np.zeros(int(idx.max()) + 1, bool)
            full[idx] = m
            masks[nm] = torch.as_tensor(full)
        print('decision-window share per task', json.dumps(mask_share), flush=True)
        # 30/11 decision-loss study: per-frame weights w_t of the train split (tools/decision_weights.py). The loss uses
        # w = 1 + alpha m with m = w_t - 1 and alpha = 1 (config check below); val diagnostics keep the window mask.
        if dl_on and cfg.decision_loss.get('weight_file'):
            assert float(cfg.decision_loss['alpha']) == 1.0, (
                'weight_file needs decision_loss.alpha 1.0 (w_t is the weight)'
            )
            wf = np.load(cfg.decision_loss['weight_file'])
            wt = torch.ones(len(masks['train']))
            wt[torch.as_tensor(wf['index'], dtype=torch.long)] = torch.as_tensor(wf['w'])
            masks['train_w'] = wt - 1.0
            if (
                'logits' in wf.files
            ):  # per-minibatch softmax weights (Wen et al. 2021): w_i = B softmax(logit_i) in the batch
                lg = torch.zeros(len(masks['train']))
                lg[torch.as_tensor(wf['index'], dtype=torch.long)] = torch.as_tensor(wf['logits'])
                masks['train_logits'] = lg
            print(
                f"decision weights {cfg.decision_loss['weight_file']}: mean {float(wf['w'].mean()):.3f} max {float(wf['w'].max()):.3f}",
                flush=True,
            )

    ep_col = np.asarray(train_ds.hf_dataset.with_format('numpy', columns=['episode_index'])['episode_index'])
    keep = json.loads(a.keep_episodes.read_text())[dname] if a.keep_episodes else None
    if keep is None:
        weights = frame_weights(ep_col, tr_meta, tr['sampling'], tr.get('group_weights'), tr.get('mix'))
    else:  # task-balanced over the kept episodes only; other frames are never drawn
        km = np.isin(ep_col, np.asarray(keep['train'], dtype=ep_col.dtype))
        weights = np.zeros(len(ep_col))
        weights[km] = frame_weights(ep_col[km], tr_meta, tr['sampling'], tr.get('group_weights'), tr.get('mix'))
        weights = weights / weights.sum()
        print(
            f'keep-episodes {a.keep_episodes}: train {len(set(ep_col[km].tolist()))} ep / {int(km.sum())} fr',
            flush=True,
        )
    # 01/12 active-motion / non-idle sampling: downweight stationary non-decision frames inside each task while preserving
    # task-balanced total weight so the policy sees ~2x more active manipulation & decision frames per step.
    idle_w = (cfg.decision_loss or {}).get('idle_sample_weight')
    if idle_w is not None and float(idle_w) < 1.0:
        vel_th = float((cfg.decision_loss or {}).get('idle_vel_thresh', 0.02))
        act_th = float((cfg.decision_loss or {}).get('idle_act_thresh', 0.02))
        cols = train_ds.hf_dataset.with_format('numpy', columns=['index', 'observation.state', 'action'])
        ridx = np.asarray(cols['index']).reshape(-1)
        st_arr = np.asarray(cols['observation.state'], dtype=np.float32)
        ac_arr = np.asarray(cols['action'], dtype=np.float32)
        dec_row = masks['train'].numpy()[ridx] if 'train' in masks else np.zeros(len(ridx), bool)
        idle = (
            (~dec_row)
            & (np.abs(st_arr[:, 6:12]).max(axis=1) < vel_th)
            & (np.abs(ac_arr[:, :6] - st_arr[:, :6]).max(axis=1) < act_th)
            & (np.abs(ac_arr[:, 6] - st_arr[:, 12]) < act_th)
        )
        task_arr = np.array([tr_meta[int(e)]['task_name'] for e in ep_col])
        idle_stats = {}
        for t in np.unique(task_arr):
            tm = task_arr == t
            orig_sum = float(weights[tm].sum())
            weights[tm & idle] *= float(idle_w)
            new_sum = float(weights[tm].sum())
            if new_sum > 0:
                weights[tm] *= orig_sum / new_sum
            idle_stats[str(t)] = round(float((tm & idle).sum() / max(1, tm.sum())), 3)
        weights = weights / weights.sum()
        print(
            f'active-motion sampling idle_w={float(idle_w)} idle_frac={float(idle.mean()):.3f} per_task={json.dumps(idle_stats)}',
            flush=True,
        )
    gen = torch.Generator().manual_seed(seed)
    sampler = torch.utils.data.WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double), len(train_ds), replacement=True, generator=gen
    )
    lk = dict(
        batch_size=int(tr['batch_size']),
        num_workers=int(tr['num_workers']),
        pin_memory=a.device == 'cuda',
        persistent_workers=int(tr['num_workers']) > 0,
    )
    train_loader = torch.utils.data.DataLoader(train_ds, sampler=sampler, drop_last=True, **lk)
    val_lk = dict(
        batch_size=int(tr['batch_size']),
        num_workers=min(2, int(tr['num_workers'])),
        pin_memory=a.device == 'cuda',
        persistent_workers=False,
    )
    val_src = val_ds
    if keep is not None and val_ds is not None:
        ve = np.asarray(val_ds.hf_dataset.with_format('numpy', columns=['episode_index'])['episode_index']).reshape(-1)
        rows = np.flatnonzero(np.isin(ve, np.asarray(keep['val'], dtype=ve.dtype)))
        val_src = torch.utils.data.Subset(val_ds, rows.tolist())
        print(f'keep-episodes: val {len(set(ve[rows].tolist()))} ep / {len(rows)} fr', flush=True)
    val_loader = torch.utils.data.DataLoader(val_src, shuffle=False, drop_last=False, **val_lk) if val_ds else None
    # 32/QĐ-HL: actions of deliberately injected errors never enter the loss (config train.mask_injected, default off)
    inj = {}
    if tr.get('mask_injected'):
        from intent_policy.policies.inject_mask import build_frame_masks

        for nm, ds, em in (('train', train_ds, tr_meta), ('val', val_ds, va_meta)):
            if ds is None:
                continue
            inj[nm] = build_frame_masks(ds, em)
            print(f'injected-error frames {nm}: {int(inj[nm][0].sum())} of {len(inj[nm][0])}', flush=True)

    inj_stat = {}

    def mask_injected(b, nm, midx):
        if nm in inj:
            from intent_policy.policies.inject_mask import apply_chunk_mask

            before = b['action_is_pad'].clone()
            b = apply_chunk_mask(b, inj[nm], midx, cfg.chunk_size)
            inj_stat['frac'] = float(
                (b['action_is_pad'] & ~before).float().mean()
            )  # share of chunk steps newly masked (log)
        return b

    stats = meta.stats
    fstats = None
    if a.init_from:
        from lerobot.policies import make_pre_post_processors
        from safetensors.torch import load_file

        policy.load_state_dict(load_file(a.init_from / 'model.safetensors'), strict=True)
        if cfg.use_forecast:
            fe = policy.forecast_encoder
            fstats = dict(
                pos_mean=fe.pos_mean.tolist(),
                pos_std=fe.pos_std.tolist(),
                q_mean=fe.q_mean.tolist(),
                q_std=fe.q_std.tolist(),
                source=f'loaded with the weights of {a.init_from} (not recomputed)',
            )
        preprocessor, postprocessor = make_pre_post_processors(
            cfg, pretrained_path=str(a.init_from), preprocessor_overrides={'device_processor': {'device': a.device}}
        )
        print(f'init from {a.init_from}: weights, normalisation and forecast statistics of the checkpoint', flush=True)
    else:
        if cfg.use_forecast:
            cols = train_ds.hf_dataset.with_format('numpy', columns=[cfg.forecast_key, cfg.forecast_valid_key])
            mu, sd = forecast_position_stats(
                np.asarray(cols[cfg.forecast_key]), np.asarray(cols[cfg.forecast_valid_key])
            )
            qm = np.asarray(stats['observation.state']['mean'], np.float64)[:6]
            qs = np.asarray(stats['observation.state']['std'], np.float64)[:6]
            policy.set_forecast_stats(mu, sd, qm, qs)
            fstats = dict(
                pos_mean=mu.tolist(),
                pos_std=sd.tolist(),
                q_mean=qm.tolist(),
                q_std=qs.tolist(),
                source='valid forecasts of the train split (all horizons, joints); qpos = train stats.json',
            )
        preprocessor, postprocessor = make_hri_act_pre_post_processors(cfg, dataset_stats=stats)
    if a.diag_every and diag_cfg:
        diag_cfg['every_steps'] = a.diag_every
    diag_batch = diag_perm = None
    if diag_cfg and cfg.use_forecast and val_ds is not None:
        rng = np.random.default_rng(seed)
        vi = np.asarray(val_ds.hf_dataset.with_format('numpy', columns=['index'])['index']).reshape(-1)
        vm = masks['val'][vi].numpy()
        nb = int(diag_cfg['batch']) // 2
        pick = np.concatenate(
            [rng.choice(np.flatnonzero(vm), nb, replace=False), rng.choice(np.flatnonzero(~vm), nb, replace=False)]
        )
        items = [val_ds[int(i)] for i in pick]
        diag_batch = preprocessor(torch.utils.data.default_collate(items))
        from lerobot.datasets.video_utils import _default_decoder_cache

        _default_decoder_cache.clear()  # no open video handle may be inherited by the forked DataLoader workers
        diag_batch = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in diag_batch.items()}
        diag_perm = torch.roll(torch.arange(len(pick)), len(pick) // 2).to(a.device)  # a different frame (other half)
    if a.lr:
        cfg.optimizer_lr_backbone = a.lr * cfg.optimizer_lr_backbone / cfg.optimizer_lr
        cfg.optimizer_lr = a.lr
    if a.lr_backbone is not None:
        cfg.optimizer_lr_backbone = a.lr_backbone
    opt_cfg = cfg.get_optimizer_preset()
    optimizer = opt_cfg.build(policy.get_optim_params())
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(tr['steps']), eta_min=0.1 * float(cfg.optimizer_lr_backbone)
        )
        if a.lr_schedule == 'cosine'
        else None
    )
    if a.lr_schedule == 'cosine_ratio':
        scheduler = torch.optim.lr_scheduler.LambdaLR(  # values bound as defaults: the names are reused later in main()
            optimizer,
            lambda s, r=float(a.lr_final_ratio), n=max(int(tr['steps']), 1): (
                r + (1.0 - r) * 0.5 * (1.0 + np.cos(np.pi * min(s, n) / n))
            ),
        )
    clip = float(tr.get('grad_clip_norm', opt_cfg.grad_clip_norm))
    scaler = torch.amp.GradScaler('cuda', enabled=tr['amp'])
    n_params = sum(p.numel() for p in policy.parameters())
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    n_fc = sum(p.numel() for p in policy.forecast_encoder.parameters()) if policy.forecast_encoder is not None else 0
    n_used = n_params - sum(p.numel() for p in policy.restricted_head.parameters())

    out = a.output_dir
    (out / 'checkpoints').mkdir(parents=True, exist_ok=True)
    step, best = 0, float('inf')
    if a.resume:
        ck = [
            p
            for p in (out / 'checkpoints').iterdir()
            if (p.name.isdigit() or p.name == 'resume')
            and (p / 'training_state.pt').exists()
            and (p / 'COMPLETE.json').exists()
        ]
        if not ck:
            raise SystemExit('--resume requested but no complete training state exists')
        ck = max(ck, key=lambda p: json.loads((p / 'pretrained_model/run_meta.json').read_text())['step'])
        verify_checkpoint(ck)
        st = torch.load(ck / 'training_state.pt', weights_only=False)
        (
            policy.load_state_dict(st['model']),
            optimizer.load_state_dict(st['optimizer']),
            scaler.load_state_dict(st['scaler']),
        )
        step, best = st['step'], st['best']
        random.setstate(st['rng']['python'])
        np.random.set_state(st['rng']['numpy'])
        torch.set_rng_state(st['rng']['torch'])
        if a.device == 'cuda':
            torch.cuda.set_rng_state_all(st['rng']['cuda'])
        gen.set_state(st['rng']['sampler'])
        if scheduler is not None:  # 03/12/2026: the LR schedule is not in training_state.pt; replay it to `step`
            for grp in optimizer.param_groups:  # (otherwise the cosine restarts from the base lr after every resume)
                grp['lr'] = grp['initial_lr']
            for _ in range(step):
                scheduler.step()
        print(f'resumed from {ck} at step {step}; sampler starts a new draw (not bitwise replay)', flush=True)
    else:
        for f in ('train_log.jsonl', 'val_log.jsonl', 'diag_log.jsonl'):
            (out / f).write_text('')
    manifest = read_jsonl(a.train_set / 'manifest.jsonl')
    with (out / 'manifest.jsonl').open('w') as f:
        for r in manifest:
            if r['dataset'] == dname:
                f.write(json.dumps(r) + '\n')
    run_meta = dict(
        model=Path(a.policy_config).stem,
        policy_config_path=a.policy_config,
        train_config_path=a.train_config,
        policy_config=json.loads(json.dumps(asdict(cfg), default=str)),
        training=tr,
        seed=seed,
        dataset=dname,
        init_from=str(a.init_from) if a.init_from else None,
        lr_override=a.lr,
        train_set=str(a.train_set),
        keep_episodes=str(a.keep_episodes) if a.keep_episodes else None,
        train_root=str(train_root),
        val_root=str(val_root) if val_ds else None,
        train_episodes=train_ds.meta.total_episodes,
        train_frames=train_ds.meta.total_frames,
        val_episodes=val_ds.meta.total_episodes if val_ds else 0,
        val_frames=val_ds.meta.total_frames if val_ds else 0,
        action_definition=ACTION_DEFINITION,
        normalization=dict(
            mapping={k: str(v) for k, v in cfg.normalization_mapping.items()},
            stats_file='stats.json (train split only)',
        ),
        forecast_stats=fstats,
        decision_window_share=mask_share or None,
        diagnostics=diag_cfg,
        policy_inputs=list(cfg.input_features)
        + ([cfg.forecast_key, cfg.forecast_valid_key] if cfg.use_forecast else []),
        params=dict(total=n_params, trainable=n_train, used_by_continuous_act=n_used, forecast_encoder=n_fc),
        optimizer=dict(
            type='AdamW (LeRobot ACT preset)',
            lr=cfg.optimizer_lr,
            lr_backbone=cfg.optimizer_lr_backbone,
            weight_decay=cfg.optimizer_weight_decay,
            grad_clip_norm=clip,
            scheduler=None
            if scheduler is None
            else dict(type=a.lr_schedule, final_ratio=getattr(a, 'lr_final_ratio', None), steps=int(tr['steps'])),
        ),
        git_commit=git_commit(),
        created=datetime.now(timezone.utc).isoformat(),
        versions=dict(
            python=platform.python_version(), torch=torch.__version__, lerobot=getattr(lerobot, '__version__', '?')
        ),
        device=torch.cuda.get_device_name(0) if a.device == 'cuda' else 'cpu',
    )
    (out / 'run_meta.json').write_text(json.dumps(run_meta, indent=1))
    (out / 'stats.json').write_text((train_root / 'meta/stats.json').read_text())
    print(
        f'{run_meta["model"]}: {dname} train {run_meta["train_episodes"]} ep / {run_meta["train_frames"]} fr, val '
        f'{run_meta["val_episodes"]} ep; params {n_params / 1e6:.3f}M (continuous ACT {n_used / 1e6:.3f}M, forecast '
        f'{n_fc}); steps {tr["steps"]} batch {tr["batch_size"]} sampling {tr["sampling"]}; device {run_meta["device"]}',
        flush=True,
    )

    def save(d: Path, state: bool):
        def write(temp):
            md = temp / 'pretrained_model'
            policy.save_pretrained(md)
            preprocessor.save_pretrained(md)
            postprocessor.save_pretrained(md)
            (md / 'run_meta.json').write_text(json.dumps(dict(run_meta, step=step, best_val_l1=best), indent=1))
            if state:
                rng = dict(
                    python=random.getstate(),
                    numpy=np.random.get_state(),
                    torch=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state_all() if a.device == 'cuda' else [],
                    sampler=gen.get_state(),
                )
                torch.save(
                    dict(
                        model=policy.state_dict(),
                        optimizer=optimizer.state_dict(),
                        scaler=scaler.state_dict(),
                        step=step,
                        best=best,
                        rng=rng,
                    ),
                    temp / 'training_state.pt',
                )

        publish_checkpoint(d, write)
        if d.name.isdigit():
            old = sorted(p for p in d.parent.iterdir() if p.name.isdigit() and (p / 'COMPLETE.json').exists())
            for previous in old[:-2]:
                shutil.rmtree(previous)

    collapse = defaultdict(int)

    def collapse_check(row: dict, kind: str) -> str | None:
        """19/QĐ-HL item 8: stop on NaN, a long-zero forecast gradient, z_H variance ~ 0 or a dead FFN (config `diagnostics.stop`)."""
        st = diag_cfg['stop']
        if not np.isfinite(row.get('loss', 0.0)):
            return 'loss is not finite'
        rules = (
            (
                'grad_zero',
                kind == 'log' and row.get('forecast_grad_norm', 1.0) < st['grad_zero_below'],
                st['grad_zero_log_rows'],
            ),
            ('zh_var', kind == 'diag' and row.get('zh_var', 1.0) < st['zh_var_below'], st['zh_var_diag_rows']),
            (
                'dead_unit',
                kind == 'diag' and row.get('dead_unit_ratio', 0.0) > st['dead_unit_above'],
                st['dead_unit_diag_rows'],
            ),
        )
        for name, hit, need in rules:
            if (name == 'grad_zero') == (kind == 'log'):
                collapse[name] = collapse[name] + 1 if hit else 0
                if collapse[name] >= need:
                    return f'{name}: {need} consecutive {"log rows" if kind == "log" else "diagnostics"}'
        return None

    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    @torch.no_grad()
    def validate() -> dict:
        policy.eval()
        g = Groups(va_meta)
        tot, n, dec_s, dec_n = 0.0, 0, 0.0, 0
        for i, b in enumerate(val_loader):
            if tr.get('val_max_batches') and i >= int(tr['val_max_batches']):
                break
            eps = b['episode_index']
            midx = b['index'].reshape(-1).cpu()
            b = mask_injected(preprocessor(b), 'val', midx)
            with torch.autocast('cuda', dtype=torch.float16, enabled=tr['amp']):
                policy.forward(b)
            per = policy.per_sample_l1(b).float().cpu()
            g.add(eps, per)
            tot, n = tot + float(per.sum()), n + len(per)
            if 'val' in masks:
                mm = masks['val'][midx]
                dec_s, dec_n = dec_s + float(per[mm].sum()), dec_n + int(mm.sum())
        policy.train()
        extra = dict(val_l1_decision=dec_s / dec_n, val_decision_samples=dec_n) if dec_n else {}
        return dict(step=step, val_l1=tot / max(n, 1), val_samples=n, **extra, **g.result('val_'))

    policy.train()
    if not a.resume:
        save(out / 'checkpoints' / '000000', state=True)
    groups = Groups(tr_meta)
    acc = defaultdict(list)
    t0 = time.time()
    s0 = step
    while step < int(tr['steps']):
        MASK_STATS = [0, 0]  # masked samples, samples seen (forecast masking only)
        for b in train_loader:
            eps = b['episode_index']
            midx = b['index'].reshape(-1).cpu()
            b = mask_injected(preprocessor(b), 'train', midx)
            # 01/12 decision-gated forecast dropout: randomly mask forecast on non-decision frames (m_t=0) while keeping
            # 100% true forecast inside decision windows (m_t=1), curing over-conditioning without stealing L1 capacity.
            nd_drop = float((cfg.decision_loss or {}).get('non_decision_forecast_drop', 0.0))
            # 06/12 (TTR-KT-05 ablation): optional drop inside decision windows too; 0.0 (default) = decision-gated.
            d_drop = float((cfg.decision_loss or {}).get('decision_forecast_drop', 0.0))
            if (nd_drop > 0.0 or d_drop > 0.0) and cfg.use_forecast and 'train' in masks:
                non_dec = ~masks['train'][midx]
                r_ = torch.rand(len(midx))
                drop = ((non_dec & (r_ < nd_drop)) | (~non_dec & (r_ < d_drop))).to(a.device)
                MASK_STATS[0] += int(drop.sum())
                MASK_STATS[1] += int(len(midx))  # 28/QĐ-KT sửa đổi 6: realised masked share
                if drop.any():
                    b[cfg.forecast_valid_key] = b[cfg.forecast_valid_key].clone()
                    b[cfg.forecast_valid_key][drop] = 0.0
                    b[cfg.forecast_key] = b[cfg.forecast_key].clone()
                    b[cfg.forecast_key][drop] = 0.0
            if dl_on:
                if 'train_logits' in masks:
                    lg = masks['train_logits'][midx]
                    b['decision_mask'] = (len(lg) * torch.softmax(lg, 0) - 1.0).to(a.device)
                else:
                    b['decision_mask'] = masks.get('train_w', masks['train'])[midx].to(a.device)
            with torch.autocast('cuda', dtype=torch.float16, enabled=tr['amp']):
                loss, info = policy.forward(b)
            if inj:
                info['inj_masked_frac'] = inj_stat.get('frac', 0.0)
            groups.add(eps, policy.per_sample_l1(b).detach().float().cpu())
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if policy.forecast_encoder is not None:
                fg = [p.grad for p in policy.forecast_encoder.parameters() if p.grad is not None]
                info['forecast_grad_norm'] = float(torch.sqrt(sum((g.float() ** 2).sum() for g in fg))) if fg else 0.0
            gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            step += 1
            if stopping:
                save(out / 'checkpoints' / f'{step:06d}', state=True)
                print(f'TRAIN_PAUSED step {step}', flush=True)
                return
            for k, v in dict(loss=loss.item(), grad_norm=float(gn), **info).items():
                acc[k].append(v)
            last = step >= int(tr['steps'])
            if step % int(tr['log_every']) == 0 or last:
                row = dict(
                    step=step,
                    **{k: float(np.mean(v)) for k, v in acc.items()},
                    **groups.result('train_'),
                    elapsed_s=round(time.time() - t0, 1),
                    steps_per_s=round((step - s0) / max(time.time() - t0, 1e-6), 3),
                )
                acc.clear()
                with (out / 'train_log.jsonl').open('a') as f:
                    f.write(json.dumps(row) + '\n')
                why = collapse_check(row, 'log') if diag_cfg else None
                if why is None and diag_batch is not None and (step % int(diag_cfg['every_steps']) == 0 or last):
                    d = dict(step=step, **policy.forecast_diagnostics(diag_batch, diag_perm))
                    d['loss'] = row['loss']
                    with (out / 'diag_log.jsonl').open('a') as f:
                        f.write(json.dumps(d) + '\n')
                    print('diag ' + ' '.join(f'{k}={v:.4g}' for k, v in d.items() if k != 'step'), flush=True)
                    why = collapse_check(d, 'diag')
                if why:
                    save(out / 'checkpoints' / f'{step:06d}', state=True)
                    (out / 'COLLAPSE.json').write_text(json.dumps(dict(step=step, reason=why, last_log=row), indent=1))
                    print(f'TRAIN_COLLAPSE step {step}: {why}', flush=True)
                    raise SystemExit(3)
                print(
                    f'step={step} loss={row["loss"]:.4f} l1={row.get("l1_loss", float("nan")):.4f} '
                    f'kld={row.get("kld_loss", float("nan")):.4f} steps/s={row["steps_per_s"]}'
                    + (f' masked_share={MASK_STATS[0] / max(MASK_STATS[1], 1):.4f}' if MASK_STATS[1] else ''),
                    flush=True,
                )
            if val_loader is not None and (step % int(tr['val_every']) == 0 or last):
                v = validate()
                with (out / 'val_log.jsonl').open('a') as f:
                    f.write(json.dumps(v) + '\n')
                print(f'step={step} val_l1={v["val_l1"]:.4f} (best {min(best, v["val_l1"]):.4f})', flush=True)
                if v['val_l1'] < best:
                    best = v['val_l1']
                    save(out / 'checkpoints' / 'best', state=False)
                    (out / 'checkpoints' / 'best' / 'best.json').write_text(json.dumps(dict(step=step, val_l1=best)))
            if tr.get('save_every') and step % int(tr['save_every']) == 0 and not last:
                save(out / 'checkpoints' / f'{step:06d}', state=True)
            if last:
                break
    save(out / 'checkpoints' / f'{step:06d}', state=True)
    save(out / 'checkpoints' / 'last', state=True)
    try:
        plot_curves(out)
    except Exception as e:  # plotting never fails a finished run
        print('curves not plotted:', e, flush=True)
    print(f'TRAIN_FINISHED {run_meta["model"]} step {step} best_val_l1 {best:.5f}', flush=True)


def plot_curves(out: Path) -> None:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    tr, va = read_jsonl(out / 'train_log.jsonl'), read_jsonl(out / 'val_log.jsonl')
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot([r['step'] for r in tr], [r.get('l1_loss', r['loss']) for r in tr], label='train L1')
    if va:
        ax[0].plot([r['step'] for r in va], [r['val_l1'] for r in va], 'o-', label='val L1 (z = 0)')
    ax[0].set_xlabel('step'), ax[0].set_ylabel('L1 (normalised action)'), ax[0].legend(), ax[0].set_yscale('log')
    keys = sorted({k for r in va for k in r if k.startswith('val_l1/task/')})
    for k in keys:
        ax[1].plot([r['step'] for r in va], [r.get(k, np.nan) for r in va], 'o-', label=k.split('/')[-1])
    ax[1].set_xlabel('step'), ax[1].set_ylabel('val L1 per task'), ax[1].legend(fontsize=7)
    fig.suptitle(out.name)
    fig.tight_layout()
    fig.savefig(out / 'curves.png', dpi=110)


if __name__ == '__main__':
    main()
