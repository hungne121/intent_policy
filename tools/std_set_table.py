"""28/QĐ-KT sửa đổi 8 (13/12/2026): per-pair verdict table of the standardized set std-1213.
Joins, for every paired non-C4 key (group, task, variant, seed, fault_type) of D_forecast / D_observed:
  - the replay re-score (tools/rescore_dataset.py output): reproduced (TCP <= 1 mm on every recorded frame), success
  - the RECORDED trajectory: min xy distance TCP - robot base (observation.tcp_pose), the 27/QĐ-KT #19 pattern
  - the recorded grade (A / G = posture gate failed, QD-DL-77) and observable contact violations (66/QĐ-DL)
Writes <dir>/std_pairs.jsonl (one row per pair) and prints a per-task table. No episode is dropped here: the rule for
non-reproducible episodes and grade G waits for the user's decision.

  ./run.sh -m tools.std_set_table --dir outputs/hrc_ds_1_0/std_set_1213
"""
import argparse, collections, json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from intent_policy.data.episode_quality import observable
from intent_policy.shared.sim_env import BASE_XY

KEY = lambda r: (r['group'], r['task'], r['variant'], int(r['seed']), r.get('fault_type'))


def rec_min_base_r(files):
    out = {}
    for f in files:
        t = pq.read_table(f, columns=['episode_index', 'observation.tcp_pose'])
        ei = t.column('episode_index').to_numpy()
        tcp = np.stack(t.column('observation.tcp_pose').to_numpy(zero_copy_only=False))[:, :2]
        r = np.linalg.norm(tcp - np.asarray(BASE_XY), axis=1)
        for e in np.unique(ei):
            out[int(e)] = float(r[ei == e].min())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', type=Path, required=True); p.add_argument('--tol-m', type=float, default=1e-3)
    p.add_argument('--min-base-r', type=float, default=0.20, help='predictive_avoidance MIN_BASE_R (configs min_base_radius_m)')
    a = p.parse_args()
    rows = []
    for sp in ('train', 'val'):
        side = {}
        for ds in ('D_forecast', 'D_observed'):
            meta = {m['episode_index']: m for m in (json.loads(l) for l in open(a.dir / f'meta/{ds}_{sp}.jsonl'))}
            want = set(map(int, (a.dir / f'pairs_{ds}_{sp}.txt').read_text().split()))
            rs_f = a.dir / f'rescore/{ds}_{sp}.jsonl'
            rs = {r['episode_index']: r for r in (json.loads(l) for l in open(rs_f))} if rs_f.exists() else {}
            mb = rec_min_base_r(sorted((a.dir / f'data/{ds}/{sp}').glob('*.parquet')))
            for e in want:
                m, r = meta[e], rs.get(e)
                side.setdefault(KEY(m), {})[ds] = dict(
                    episode_index=e, grade=m.get('quality_grade'),
                    observable_violation=any(observable(v) for v in m.get('contact_classes', {}).values() if v.get('violation')),
                    rec_min_base_r_m=round(mb.get(e, float('nan')), 4),
                    replayed=r is not None, error=None if r is None else r.get('error'),
                    reproduced=None if r is None or r.get('reproduced_max_m') is None else r['reproduced_max_m'] <= a.tol_m,
                    first_dev_tick=None if r is None else r.get('first_dev_tick'),
                    success_new=None if r is None else r.get('success'), failure_state=None if r is None else r.get('failure_state'))
        for k, v in side.items():
            rows.append(dict(split=sp, group=k[0], task=k[1], variant=k[2], seed=k[3], fault_type=k[4], **{d.split('_')[1]: v[d] for d in v}))
    with open(a.dir / 'std_pairs.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    T = collections.defaultdict(collections.Counter)
    for r in rows:
        t = T[(r['split'], r['task'])]; t['pairs'] += 1
        F, O = r['forecast'], r['observed']
        t['G (either)'] += F['grade'] == 'G' or O['grade'] == 'G'
        t['viol (either)'] += F['observable_violation'] or O['observable_violation']
        t[f'base_r<{a.min_base_r} (either)'] += min(F['rec_min_base_r_m'], O['rec_min_base_r_m']) < a.min_base_r
        t['replayed both'] += F['replayed'] and O['replayed']
        t['reproduced both'] += bool(F['reproduced']) and bool(O['reproduced'])
        t['replay ok+success both'] += bool(F['reproduced'] and F['success_new']) and bool(O['reproduced'] and O['success_new'])
    cols = ['pairs', 'G (either)', 'viol (either)', f'base_r<{a.min_base_r} (either)', 'replayed both', 'reproduced both', 'replay ok+success both']
    print('| split | task | ' + ' | '.join(cols) + ' |'); print('|' + '---|' * (len(cols) + 2))
    for (sp, task), t in sorted(T.items()):
        print(f'| {sp} | {task} | ' + ' | '.join(str(t[c]) for c in cols) + ' |')


if __name__ == '__main__':
    main()
