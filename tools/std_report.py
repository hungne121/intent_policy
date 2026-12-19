"""28/QĐ-KT (13/12/2026): result tables of the IA-ACT experiment plan, written to outputs/official/thuc_nghiem/.
Groups (never mixed in one comparison):
  B_old60k   old main-table 60k models (train_set_full), eval 13/12 on look seeds 300860-300879 (I2 re-run with the box cake)
  C_std1213  std-1213 ablation, 20k looks (N1, seeds 300860-300879) + robustness (N1 forecast masked, N5 spatial_fault)
  A_official official 05/12 models, final2 eval (seeds 300800-300819; I2 scored with the old ellipsoid cake)
Tables:
  motivation_results.csv      per model: CSR, OC, CT, HCS, CFR, TSync, Rsp, anticipated share, AM, numbers of episodes / rounds
  collaboration_results.csv   per model: fluency (robot / human idle ratio, concurrent activity) on all and on successful episodes
  failure_types.csv           per model x task: failures by failure_state, episodes without any robot grasp, grasp drops
  robustness_results.csv      C arms: CSR true / masked / N5 on the same tasks, drop, paired McNemar true vs masked
  ablation_results.csv        pre-chosen paired comparisons (2x2 Base / +DG / +AM / Full, Full vs Uniform+AM, A-ACT vs Base)
                              under N1, N1 masked and N5
  learning_curves.csv         C arms: val L1 per validation step (val_log.jsonl) + look CSR
Metric definitions: tools/std_stop_rule.py (= final2_1205/final_tables.py, 22-25/QĐ-KT).

  ./run.sh -m tools.std_report
"""

import ast
import collections
import csv
import glob
import json
from pathlib import Path

import numpy as np

from tools.std_stop_rule import arm_row, load, mcnemar_exact, paired

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'outputs/hrc_ds_1_0/std_1213_runs'
OUT = ROOT / 'outputs/official/thuc_nghiem'
OFF = ROOT / 'outputs/hrc_ds_1_0/final2_1205/f2'


def read_cells(pattern):
    """task -> seed -> record for every episodes.jsonl under the glob pattern."""
    out = collections.defaultdict(dict)
    for f in glob.glob(str(pattern), recursive=True):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                if isinstance(r.get('metrics'), str):
                    r['metrics'] = ast.literal_eval(r['metrics'])
                out[r['task']][int(r['seed'])] = r
    return out


def models():
    m = {}
    for (a, s), X in load(R / 'old60k/pod').items():
        m[('B_old60k', a, s, 'N1')] = X
    for (a, s), X in load(R).items():
        if not a.startswith('old_'):
            m[('C_std1213', a, s, 'N1')] = X
    for arm in ('base', 'dg', 'am', 'full', 'unif_am'):
        for cond, pre in (('N1_masked', 'n1m'), ('N5', 'n5')):
            X = read_cells(R / f'rob20k/rob/{arm}/{pre}_*/**/episodes.jsonl')
            if X:
                m[('C_std1213', arm, 20000, cond)] = X
    for name in ('IA-ACT_R3A', 'A-ACT-FT', 'R-ACT-FT'):
        X = collections.defaultdict(dict)  # nominal cells only (W1 linger / W3 contest are separate variants)
        for t in ('I1', 'I2', 'I3', 'C1', 'C2', 'C3', 'W1', 'W2', 'W3'):
            X.update(read_cells(OFF / f'{name}/n1_{t}_true/**/episodes.jsonl'))
        if X:
            m[('A_official', name, None, 'N1')] = X
    return m


def write(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f'{name}: {len(rows)} rows')


def rnd(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    M = models()
    rows, collab, fails = [], [], []
    for (g, a, s, cond), X in sorted(M.items(), key=lambda kv: str(kv[0])):
        rows.append(rnd(dict(group=g, model=a, step=s, condition=cond, **arm_row(X))))
        eps = [r for t in X.values() for r in t.values()]
        for lab, sel in (('all', eps), ('success', [r for r in eps if r['success']])):
            fl = [r.get('fluency') or {} for r in sel]
            mean = lambda k: (
                float(np.mean([x[k] for x in fl if x.get(k) is not None]))
                if any(x.get(k) is not None for x in fl)
                else None
            )
            collab.append(
                rnd(
                    dict(
                        group=g,
                        model=a,
                        step=s,
                        condition=cond,
                        episodes=lab,
                        n=len(sel),
                        robot_idle_ratio=mean('robot_idle_ratio'),
                        human_idle_ratio=mean('human_idle_ratio'),
                        concurrent_activity=mean('concurrent_activity'),
                        task_time_s=mean('task_time_s'),
                    )
                )
            )
        for t, S in sorted(X.items()):
            c = collections.Counter(
                str(r.get('failure_state') or r.get('failure_reason')) for r in S.values() if not r['success']
            )
            fails.append(
                dict(
                    group=g,
                    model=a,
                    step=s,
                    condition=cond,
                    task=t,
                    n=len(S),
                    success=sum(r['success'] for r in S.values()),
                    no_robot_grasp=sum(
                        1 for r in S.values() if not any(e.get('event') == 'robot_grasp' for e in r.get('events', []))
                    ),
                    grasp_drops=sum(int(r.get('grasp_drops') or 0) for r in S.values()),
                    failure_states=json.dumps(dict(c), ensure_ascii=False),
                )
            )
    write('motivation_results.csv', rows)
    write('collaboration_results.csv', collab)
    write('failure_types.csv', fails)

    # robustness: same tasks under the three conditions, paired McNemar true vs masked
    rob = []
    for arm in ('base', 'dg', 'am', 'full', 'unif_am'):
        T, Mk, N5 = (M.get(('C_std1213', arm, 20000, c)) for c in ('N1', 'N1_masked', 'N5'))
        if not T:
            continue
        row = dict(model=arm, step=20000)
        if Mk:
            ts = sorted(set(T) & set(Mk))
            keys = [(t, s) for t in ts for s in set(T[t]) & set(Mk[t])]
            b = sum(T[t][s]['success'] and not Mk[t][s]['success'] for t, s in keys)
            c = sum(Mk[t][s]['success'] and not T[t][s]['success'] for t, s in keys)
            ct, cm = np.mean([T[t][s]['success'] for t, s in keys]), np.mean([Mk[t][s]['success'] for t, s in keys])
            row.update(
                masked_tasks=len(ts),
                csr_true=ct,
                csr_masked=cm,
                drop_masked=ct - cm,
                true_only=b,
                masked_only=c,
                p_mcnemar=mcnemar_exact(b, c),
            )
        if N5:
            ts = sorted(set(T) & set(N5))
            keys = [(t, s) for t in ts for s in set(T[t]) & set(N5[t])]
            ct, cn = np.mean([T[t][s]['success'] for t, s in keys]), np.mean([N5[t][s]['success'] for t, s in keys])
            row.update(n5_tasks=len(ts), csr_true_same_tasks=ct, csr_n5=cn, drop_n5=ct - cn)
        rob.append(rnd(row))
    write('robustness_results.csv', rob)

    # pre-chosen ablation comparisons (plan 13/12 §6): x vs y, under each condition
    COMP = [
        ('dg', 'base'),
        ('am', 'base'),
        ('full', 'base'),
        ('full', 'am'),
        ('full', 'dg'),
        ('full', 'unif_am'),
        ('base', 'aact'),
        ('ract', 'aact'),
        ('full', 'ract'),
    ]
    abl = []
    for x, y in COMP:
        for cond in ('N1', 'N1_masked', 'N5'):
            X, Y = M.get(('C_std1213', x, 20000, cond)), M.get(('C_std1213', y, 20000, cond))
            if not X or not Y:
                continue
            p = paired(X, Y)
            abl.append(
                rnd(
                    dict(
                        comparison=f'{x} vs {y}',
                        condition=cond,
                        step=20000,
                        csr_x_only=p['csr']['x_only'],
                        csr_y_only=p['csr']['y_only'],
                        csr_p=p['csr']['p'],
                        tsync_n=p['tsync']['n'],
                        tsync_diff_s=p['tsync']['mean_diff'],
                        tsync_p=p['tsync']['p'],
                        rsp_n=p['rsp']['n'],
                        rsp_diff_s=p['rsp']['mean_diff'],
                        rsp_p=p['rsp']['p'],
                        ct_n=p['ct']['n'],
                        ct_diff_s=p['ct']['mean_diff'],
                        ct_p=p['ct']['p'],
                    )
                )
            )
    write('ablation_results.csv', abl)

    # official 05/12 models (final2): adaptation conditions, from the existing logs (plan 13/12 §5; no re-run)
    from intent_policy.benchmark import metrics as BM

    CELLS = [
        ('N1', lambda t: f'n1_{t}', ['I1', 'I2', 'I3', 'C1', 'C2', 'C3', 'W1', 'W2', 'W3']),
        ('intrusion (W1 linger, W3 contest)', lambda t: f'n1_{t}', ['W1linger', 'W3contest']),
        ('N5 spatial fault', lambda t: f'n5_spatial_{t}', ['I1', 'I3', 'C1', 'C3', 'W1', 'W2']),
        ('N6 intention change', lambda t: f'n6_{t}', ['I3']),
        ('N7 object displaced', lambda t: f'n7_{t}', ['I1', 'I2', 'I3', 'C1', 'W2', 'W3']),
    ]
    off = []
    for name in ('IA-ACT_R3A', 'A-ACT-FT', 'R-ACT-FT'):
        for cond, cell, tasks in CELLS:
            for fc in ('true', 'masked'):
                eps = [
                    json.loads(l)
                    for t in tasks
                    for f in glob.glob(str(OFF / f'{name}/{cell(t)}_{fc}/**/episodes.jsonl'), recursive=True)
                    for l in open(f)
                    if l.strip()
                ]
                for r in eps:
                    if isinstance(r.get('metrics'), str):
                        r['metrics'] = ast.literal_eval(r['metrics'])
                if not eps:
                    continue
                dsr = [m['DSR']['value'] for m in (BM.episode_metrics(r)['metrics'] for r in eps) if m['DSR']['den']]
                X = collections.defaultdict(dict)
                for r in eps:
                    X[r['task'] + ('' if r['variant'] == 'nominal' else ':' + r['variant'])][int(r['seed'])] = r
                row = arm_row(X)
                fs = collections.Counter(
                    str(r.get('failure_state') or r.get('failure_reason')) for r in eps if not r['success']
                )
                off.append(
                    rnd(
                        dict(
                            model=name,
                            condition=cond,
                            forecast=fc,
                            n=len(eps),
                            csr=row['csr'],
                            oc=row['oc'],
                            ct=row['ct'],
                            tsync=row['tsync'],
                            rsp=row['rsp'],
                            dsr=float(np.mean(dsr)) if dsr else None,
                            dsr_n=len(dsr),
                            failures=json.dumps(dict(fs.most_common(4)), ensure_ascii=False),
                        )
                    )
                )
    write('robustness_official.csv', off)

    lc = []
    for f in sorted(glob.glob(str(R / 'pod_*/abl/*/val_log.jsonl'))):
        arm = Path(f).parent.name
        for l in open(f):
            if l.strip():
                v = json.loads(l)
                lc.append(rnd(dict(model=arm, step=int(v['step']), val_l1=v.get('val_l1'), source='val_log')))
    for (g, a, s, cond), X in M.items():
        if g == 'C_std1213' and cond == 'N1':
            lc.append(rnd(dict(model=a, step=s, look_csr=arm_row(X)['csr'], source='look N1 300860-300879')))
    write('learning_curves.csv', lc)


if __name__ == '__main__':
    main()
