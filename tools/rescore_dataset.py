"""28/QĐ-KT sửa đổi 8 (13/12/2026): re-score recorded expert episodes under eval-rules-2026-12-12 by REPLAYING their recorded
actions through HRCEnv (the evaluator of every policy run), without rendering. One JSON line per episode:
  reproduced    max |TCP_replay - observation.tcp_pose| over the recorded frames (state before each action, as recorded)
  success / failure_state / grade / observable_violations   from HRCEnv._finish (new rules)
  min_base_r_m  min xy distance TCP - robot base (shared.sim_env.BASE_XY): the 27/QĐ-KT #19 pattern (safety filter pushed
                the TCP inside predictive_avoidance MIN_BASE_R)
  The N1 variation (speed scale, start shift, pause, TCP offset) and the layout variation v2 are the RECORDED ones (meta 'variation'): configs changed
  after collection (52/QĐ-HL turned C2 / I1 / W3 / C4 variation off), so the env's own draw would not match the data.
  Tasks are scored in full (HRC_FULL_TASKS=1): the demos are full tasks, the 52/QĐ-HL shortened I1 / C4 is a benchmark rule.
The physical state does not depend on the forecast (the recorded action is applied; the person reacts to the robot), so N5
episodes replay with the evaluator's own fault (forecast only) and observed episodes replay in the env's forecast mode.

  ./run.sh -m tools.rescore_dataset --meta <ds>/meta/hrc_episodes.jsonl --data <ds>/data/chunk-000/file-*.parquet \
      --out rescore.jsonl [--episodes 0 5 9] [--skip-tasks C4]
"""

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

os.environ['HRC_FULL_TASKS'] = '1'
import intent_policy.envs.hrc_env as H
import intent_policy.shared.layout_variation as LV
import intent_policy.shared.variation as V
from intent_policy.envs import HRCEnv, HRCEnvConfig
from intent_policy.shared.sim_env import BASE_XY


def _no_render(ep, cameras, image_hw):  # scoring only: the policy observation (3 camera renders) is not needed
    return None


H.policy_observation = _no_render


def episodes_from(data_files, want):
    out = {}
    for f in data_files:
        t = pq.read_table(f, columns=['episode_index', 'frame_index', 'action', 'observation.tcp_pose'])
        ei = np.asarray(t.column('episode_index').to_numpy())
        for e in np.unique(ei):
            if want is not None and int(e) not in want:
                continue
            m = ei == e
            fi = np.asarray(t.column('frame_index').to_numpy())[m]
            o = np.argsort(fi)
            act = np.stack(t.column('action').to_numpy(zero_copy_only=False)[m])[o]
            tcp = np.stack(t.column('observation.tcp_pose').to_numpy(zero_copy_only=False)[m])[o][:, :3]
            out[int(e)] = (act.astype(float), tcp.astype(float))
    return out


def rescore(meta, act, tcp_rec):
    g = meta['group']
    V.sample_variation = lambda seed, cfg, _v=meta.get('variation'): copy.deepcopy(_v)  # the recorded N1 variation
    # 13/12: the recorded layout variation v2 too (52/QĐ-HL 05/12 switched its levels off for I1 / W3 / C2 / C4 AFTER most of
    # the collection, so the current per-task draw would put the objects elsewhere than in the recorded episode)
    v2 = meta.get('variation_v2')
    LV.enabled = lambda cfg=None, _on=v2 is not None: _on
    LV.spec = lambda seed, cfg=None, _v=v2: copy.deepcopy(_v)
    LV.for_task = lambda sp, task, cfg=None: dict(sp)
    cfg = HRCEnvConfig(
        group=g, allowed_splits=['train', 'val'], fault_type=meta.get('fault_type') if g == 'N5' else None
    )
    env = HRCEnv(meta['task_name'], meta['task_variant'], cfg)
    t0 = time.time()
    env.reset(seed=int(meta['seed']), options={'task': meta['task_name'], 'variant': meta['task_variant']})
    ep = env.ep
    var_ok = json.dumps(ep.variation or None, default=str, sort_keys=True) == json.dumps(
        meta.get('variation'), default=str, sort_keys=True
    )
    dev, rb, rec, err = [], [], None, None
    try:
        for a in act:
            p = np.asarray(ep.tcp(), float)
            dev.append(float(np.linalg.norm(p - tcp_rec[len(dev)])))
            rb.append(float(np.linalg.norm(p[:2] - np.asarray(BASE_XY))))
            _, _, te, tr, info = env.step(a)
            if te or tr:
                rec = info['episode']
                break
        if rec is None:  # recorded actions ran out first: score the state reached
            rec = env._finish(False)
    except Exception as exc:  # noqa: BLE001 - reported per episode, never hidden
        err = f'{type(exc).__name__}: {str(exc)[:200]}'
    env.close()
    row = dict(
        episode_index=meta['episode_index'],
        episode_id=meta['episode_id'],
        group=g,
        task=meta['task_name'],
        variant=meta['task_variant'],
        seed=int(meta['seed']),
        fault_type=meta.get('fault_type'),
        mode=meta.get('mode'),
        frames=len(act),
        replayed=len(dev),
        reproduced_max_m=round(max(dev), 6) if dev else None,
        first_dev_tick=next((i for i, d in enumerate(dev) if d > 1e-3), None),
        min_base_r_m=round(min(rb), 4) if rb else None,
        variation_match=bool(var_ok),
        error=err,
        recorded_success=meta.get('success'),
        wall_s=round(time.time() - t0, 1),
    )
    if rec is not None:
        row.update(
            success=rec['success'],
            failure_state=rec.get('failure_state'),
            failure_reason=rec.get('failure_reason'),
            grade=rec.get('grade'),
            grade_reasons=rec.get('grade_reasons'),
            observable_violations=rec.get('observable_violations'),
            ticks=rec.get('ticks'),
            rules_version=rec.get('rules_version'),
            ct_s=rec.get('ct_s'),
            duration_s=rec.get('duration_s'),
            metrics=rec.get('metrics'),
            fluency=rec.get('fluency'),
        )  # 14/12: expert timing
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--meta', type=Path, required=True)
    p.add_argument('--data', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--episodes', type=int, nargs='*', default=None)
    p.add_argument('--skip-tasks', nargs='*', default=['C4'])
    a = p.parse_args()
    metas = {m['episode_index']: m for m in (json.loads(l) for l in open(a.meta) if l.strip())}
    want = set(a.episodes) if a.episodes else {i for i, m in metas.items() if m['task_name'] not in a.skip_tasks}
    done = set()
    if a.out.exists():
        done = {json.loads(l)['episode_index'] for l in open(a.out) if l.strip()}
    want -= done
    data = episodes_from(a.data, want)
    with open(a.out, 'a') as f:
        for e in sorted(data):
            row = rescore(metas[e], *data[e])
            f.write(json.dumps(row) + '\n')
            f.flush()
            print(
                json.dumps(
                    {
                        k: row.get(k)
                        for k in (
                            'episode_id',
                            'reproduced_max_m',
                            'success',
                            'failure_state',
                            'grade',
                            'min_base_r_m',
                            'variation_match',
                            'error',
                            'wall_s',
                        )
                    }
                ),
                flush=True,
            )


if __name__ == '__main__':
    main()
