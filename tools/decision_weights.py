"""30/11/2026 decision-loss study (nhat_ky_trao_doi.tex, docs/thesis_material/decision_window_analysis.tex): per-frame loss
weights w_t of the D_forecast train split for one weighting variant -> npz {index, w} read by tools/train_policy.py through
`decision_loss.weight_file` (the loss then uses w_t directly: L = sum w a / sum w, same normaliser as the windows).

Variants (`--variant`), m_t in [0, 1] and w_t = 1 + alpha_t m_t unless stated:
  windows        m_t = 1 inside an event window of the policy yaml (= the built-in mask; for checking equivalence)
  chunk          m_t = share of the predicted chunk [t, t+chunk) inside a window (the loss covers the whole chunk)
  share          windows, alpha per task so that the windows carry loss share `--share` (s): alpha = s(1-p)/((1-s)p) - 1
  ape_step       Wen et al. 2021 (Keyframe-Focused Visual Imitation Learning, ICML): copycat = per-task linear regression
                 of a_t on the previous `--hist` actions; APE = |a_t - copycat|; top `--top` share -> w = `--W`, else 1
  ape_softmax    Wen et al. 2021 softmax form: w = N softmax(APE / tau) per task, tau set so the top `--top` frames get
                 the loss share of ape_step (`--W`, `--top`)
  mstar          intent-caused divergence: d_t = |a_fc(t) - a_obs(t)|_1 (raw action, paired observed episode, same
                 group/task/variant/seed); m_t = 1 on the frames with the largest d_t, as many as the task's box-window
                 frames (and d_t > eps, eps = p99 of d over the first `--quiet` s); same alpha as windows
  combined       theory window x data: m_t = clip(d_t / p90(d in windows), 0, 1) inside a window, 0 outside
  tent           windows with a triangular profile: 1 at the event, 0 at the window ends (fault_recovery: peak at fault_start)
`--match-share` (binary m: mstar) sets alpha per task so the extra-weight frames carry the same loss share as the windows
variant with `--alpha` (same budget, only the frames differ).
Unpaired episodes (no observed twin) get m_t = 0 for mstar / combined (reported).
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def read_split(root: Path):
    df = pd.concat(
        [
            pd.read_parquet(f, columns=['index', 'episode_index', 'timestamp', 'action'])
            for f in sorted(glob.glob(str(root / 'data/*/*.parquet')))
        ],
        ignore_index=True,
    )
    df = df.sort_values('index').reset_index(drop=True)
    meta = {m['episode_index']: m for m in map(json.loads, open(root / 'meta/hrc_episodes.jsonl'))}
    return df, np.stack(df['action'].to_numpy()).astype(np.float32), meta


def window_mask(df, meta, windows):
    from intent_policy.policies.decision_windows import decision_mask

    m, share = decision_mask(df['episode_index'].to_numpy(), df['timestamp'].to_numpy(), meta, windows)
    return m.astype(np.float32), share


def per_episode(df):
    e = df['episode_index'].to_numpy()
    for k in np.unique(e):
        yield k, np.flatnonzero(e == k)


def ape(df, act, meta, hist):
    """Copycat linear regression per task on the previous `hist` actions (+bias); APE per frame (first frames: 0)."""
    task = np.array([meta[int(k)]['task_name'] for k in df['episode_index']])
    out = np.zeros(len(df), np.float32)
    parts = {}
    for k, r in per_episode(df):
        if len(r) <= hist:
            continue
        win = np.lib.stride_tricks.sliding_window_view(act[r], hist, axis=0)[:-1]  # (n-hist, D, hist): a_{t-hist..t-1}
        X = np.concatenate([win.reshape(len(win), -1), np.ones((len(win), 1), np.float32)], 1)
        parts.setdefault(meta[int(k)]['task_name'], []).append((X, act[r[hist:]], r[hist:]))
    for tk, ps in parts.items():
        X, Y, rows = (np.concatenate([q[i] for q in ps]) for i in range(3))
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
        out[rows] = np.abs(Y - X @ beta).sum(1)
    return out, task


def divergence(df, act, meta, obs_root):
    odf, oact, ometa = read_split(obs_root)
    key = lambda m: (m['group'], m['task_name'], m.get('task_variant'), int(m['seed']))
    oidx = {key(m): k for k, m in ometa.items()}
    oe = odf['episode_index'].to_numpy()
    d = np.full(len(df), np.nan, np.float32)
    for k, r in per_episode(df):
        ko = oidx.get(key(meta[int(k)]))
        if ko is None:
            continue
        ro = np.flatnonzero(oe == ko)
        n = min(len(r), len(ro))
        d[r[:n]] = np.abs(act[r[:n]] - oact[ro[:n]]).sum(1)
        d[r[n:]] = d[r[n - 1]] if n else np.nan
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--train-set', type=Path, required=True)
    p.add_argument('--policy-config', type=Path, default=Path('configs/policy/ia_act_dl.yaml'))
    p.add_argument(
        '--variant',
        required=True,
        choices=['windows', 'chunk', 'share', 'ape_step', 'ape_softmax', 'mstar', 'combined', 'tent'],
    )
    p.add_argument('--alpha', type=float, default=2.0)
    p.add_argument('--share', type=float, default=0.35)
    p.add_argument('--hist', type=int, default=5)
    p.add_argument('--top', type=float, default=0.10)
    p.add_argument('--W', type=float, default=5.0)
    p.add_argument('--tau', type=float, default=1.0)
    p.add_argument('--quiet', type=float, default=1.5)
    p.add_argument('--chunk', type=int, default=40)
    p.add_argument('--match-share', action='store_true')
    p.add_argument('--batch', type=float, default=32.0, help='ape_softmax: weight cap (minibatch size)')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    root = a.train_set / 'D_forecast/train'
    df, act, meta = read_split(root)
    # 30/11 smoke: raw actions (joint rad + gripper), not the policy normalisation: one joint has std 0.0016 rad, so a
    # 0.01 rad difference became ~6 normalised units and dominated d_t and APE (eps of m* was 11-14 instead of ~0).
    y = yaml.safe_load(open(a.policy_config))
    windows = y.get('policy', y)['decision_loss']['event_windows']
    task = np.array([meta[int(k)]['task_name'] for k in df['episode_index']])
    rep = dict(variant=a.variant, args={k: str(v) for k, v in vars(a).items()}, frames=len(df))
    win, rep['window_share'] = window_mask(df, meta, windows)
    alpha = np.full(len(df), a.alpha, np.float32)
    if a.variant == 'windows':
        m = win
    elif a.variant == 'chunk':
        m = np.zeros(len(df), np.float32)
        for _, r in per_episode(df):
            c = np.concatenate([[0], np.cumsum(win[r])])
            j = np.arange(len(r))
            hi = np.minimum(j + a.chunk, len(r))
            m[r] = (c[hi] - c[j]) / (hi - j)
    elif a.variant == 'tent':
        from intent_policy.policies.decision_windows import episode_windows

        m = np.zeros(len(df), np.float32)
        t_all = df['timestamp'].to_numpy()
        for k, r in per_episode(df):
            t = t_all[r]
            for lo, hi, kind in episode_windows(meta[int(k)], windows):
                pk = lo + float(windows[kind].get('t_before', 0.0)) if kind != 'fault_recovery' else lo
                left = np.where(t <= pk, (t - lo) / max(pk - lo, 1e-6), (hi - t) / max(hi - pk, 1e-6))
                left = np.where((t >= lo - 1e-6) & (t <= hi + 1e-6), np.clip(left, 0, 1), 0)
                if pk - lo < 1e-6:
                    left = np.where(
                        (t >= lo - 1e-6) & (t <= hi + 1e-6), np.clip((hi - t) / max(hi - lo, 1e-6), 0, 1), 0
                    )
                m[r] = np.maximum(m[r], left)
    elif a.variant == 'share':
        m = win
        rep['alpha_task'] = {}
        for tk in np.unique(task):
            pk = float(win[task == tk].mean())
            al = a.share * (1 - pk) / ((1 - a.share) * pk) - 1 if pk > 0 else 0.0
            alpha[task == tk] = max(al, 0.0)
            rep['alpha_task'][str(tk)] = round(max(al, 0.0), 3)
    elif a.variant in ('ape_step', 'ape_softmax'):
        e, _ = ape(df, act, meta, a.hist)
        w = np.ones(len(df), np.float32)
        logits = None if a.variant == 'ape_step' else np.zeros(len(df), np.float32)
        for tk in np.unique(task):
            s = task == tk
            if a.variant == 'ape_step':
                w[s] = np.where(e[s] >= np.quantile(e[s], 1 - a.top), a.W, 1.0)
            else:  # Wen's softmax is taken per minibatch: w_i = B softmax(APE_i / tau) over the batch (train_policy.py,
                # `logits` in the weight file). tau per task: simulated batches of the task, chosen so the top `--top`
                # APE frames carry on average the loss share of ape_step (same budget, only the profile differs)
                target = a.W * a.top / (a.W * a.top + 1 - a.top)
                es = e[s]
                top_m = es >= np.quantile(es, 1 - a.top)
                rng = np.random.default_rng(0)
                bi = rng.integers(0, len(es), (2000, int(a.batch)))
                eb, tb = es[bi], top_m[bi]

                def share(t):
                    z = np.exp((eb - eb.max(1, keepdims=True)) / t)
                    z = z / z.sum(1, keepdims=True)
                    return float((z * tb).sum(1).mean())

                lo, hi = 1e-4 * es.std(), 1e3 * es.std()
                for _ in range(60):
                    mid = np.sqrt(lo * hi)
                    lo, hi = (mid, hi) if share(mid) > target else (lo, mid)
                logits[s] = es / hi
                rep.setdefault('tau_task', {})[str(tk)] = float(hi)
        m, alpha = w - 1.0, np.ones(len(df), np.float32)
        rep['ape_mean_task'] = {str(tk): round(float(e[task == tk].mean()), 4) for tk in np.unique(task)}
    else:
        obs = a.train_set / 'D_observed/train'
        d = divergence(df, act, meta, obs)
        rep['unpaired_frames'] = int(np.isnan(d).sum())
        t = df['timestamp'].to_numpy()
        m = np.zeros(len(df), np.float32)
        rep['eps_task'] = {}
        for tk in np.unique(task):
            s = (task == tk) & ~np.isnan(d)
            if not s.any():
                continue
            eps = float(np.quantile(d[s & (t < a.quiet)], 0.99)) if (s & (t < a.quiet)).any() else 0.0
            rep['eps_task'][str(tk)] = round(eps, 4)
            if a.variant == 'mstar':  # 30/11 smoke: sims are deterministic (eps = 0) and the paths never re-merge, so
                # 1[d > eps] marks most frames after the first divergence; instead take as many frames as the box windows
                # (share p of the task) with the largest d_t: same budget as `windows`, only the choice of frames differs
                k = int(round(float(win[task == tk].mean()) * (task == tk).sum()))
                idx = np.flatnonzero(s)
                top = idx[np.argsort(d[idx])[::-1][:k]]
                top = top[d[top] > eps]
                m[top] = 1.0
            else:
                sw = s & (win > 0)
                ref = float(np.quantile(d[sw], 0.9)) if sw.any() else 1.0
                m[sw] = np.clip(d[sw] / max(ref, 1e-6), 0, 1)
    if a.match_share:
        rep['alpha_task'] = {}
        for tk in np.unique(task):
            s_ = task == tk
            pw = float(win[s_].mean())
            sw = (1 + a.alpha) * pw / ((1 + a.alpha) * pw + 1 - pw)
            pk = float((m[s_] > 0).mean())
            al = sw * (1 - pk) / ((1 - sw) * pk) - 1 if pk > 0 else 0.0
            alpha[s_] = max(al, 0.0)
            rep['alpha_task'][str(tk)] = round(max(al, 0.0), 3)
    w = 1.0 + alpha * m
    rep['loss_share_task'] = {}
    for tk in np.unique(task):  # share of the loss weight on the frames that get extra weight (w > 1)
        s = task == tk
        rep['loss_share_task'][str(tk)] = dict(
            p=round(float((w[s] > 1 + 1e-6).mean()), 4),
            s=round(float(w[s][w[s] > 1 + 1e-6].sum() / w[s].sum()), 4),
            w_max=round(float(w[s].max()), 3),
        )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    extra = {'logits': logits} if a.variant == 'ape_softmax' else {}
    np.savez(a.out, index=df['index'].to_numpy(), w=w.astype(np.float32), **extra)
    a.out.with_suffix('.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in rep if k != 'args'}))


if __name__ == '__main__':
    main()
