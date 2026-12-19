"""28/QĐ-KT sửa đổi 9-12 (13/12/2026): group-sequential stop rule + full metric table of the std-1213 ablation (phase A).
Reads the look evaluations fetched from the pods (<dir>/**/ev/look_<arm>_<step>/n1_<task>/*/episodes.jsonl).
Per arm and look (same definitions as the main table, outputs/hrc_ds_1_0/final2_1205/final_tables.py, 22-25/QĐ-KT):
  episode level (macro over tasks): CSR, OC, CT, HCS, CFR;  round level (I / C tasks): TSync, Rsp (signed, < 0 = anticipated),
  share anticipated, execution part (TSync - Rsp where the cue is the person's finish: I1 I2 I3 C2), AM = -Rsp.
Per comparison (pairs on task, seed[, round]): CSR exact McNemar; TSync, Rsp, CT Wilcoxon signed-rank.
Stop rule (sửa đổi 12): the endpoints CSR, TSync, Rsp (thesis priority: timing metrics, CSR secondary) are each tested at every
look against the O'Brien-Fleming nominal level (3 planned looks, alpha 0.05 two-sided: p < 0.00052 / 0.0141 / 0.0451). An
endpoint is decided at its first crossing or at the last look; a comparison stops when its three endpoints are decided; an arm
stops when all its comparisons have stopped. Other metrics are reported, not tested for stopping.
Sources: Pocock 1977 "Group sequential methods in the design and analysis of clinical trials"; O'Brien, Fleming 1979
"A multiple testing procedure for clinical trials"; McNemar 1947 "Note on the sampling error of the difference between
correlated proportions or percentages"; Wilcoxon 1945 "Individual comparisons by ranking methods".

  ./run.sh -m tools.std_stop_rule --dir outputs/hrc_ds_1_0/std_1213_runs [--last-look 40000]
"""

import argparse
import ast
import glob
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from intent_policy.benchmark import metrics as BM

P_NOM = {20000: 0.00052, 40000: 0.0141, 60000: 0.0451}
COMPARISONS = [
    ('dg', 'base'),
    ('am', 'base'),
    ('full', 'base'),
    ('full', 'unif_am'),
    ('full', 'aact'),
    ('full', 'ract'),
    ('aact', 'ract'),
]
ARMS = sorted({a for c in COMPARISONS for a in c})
TS_TASKS = ['C1', 'C2', 'C3', 'I1', 'I2', 'I3']
CUE_IS_FINISH = {'I1', 'I2', 'I3', 'C2'}
ENDPOINTS = ('csr', 'tsync', 'rsp')


def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def per_round(r, task):
    o = {}
    for ro in BM.metric_input(r)['rounds']:
        th, tr_, tt, tp = (BM._num(ro.get(k)) for k in ('t_H_ready', 't_R_ready', 't_trigger', 't_response'))
        ts = abs(tr_ - th) if th is not None and tr_ is not None else None
        rsp = (tp - tt) if tp is not None and tt is not None else None
        ex = (ts - rsp) if ts is not None and rsp is not None and task in CUE_IS_FINISH else None
        o[ro['round_id']] = dict(tsync=ts, rsp=rsp, exe=ex)
    return o


def ep_level(r):
    m = BM.episode_metrics(r)['metrics']
    g = lambda k: m[k]['value'] if m[k]['den'] else None
    return dict(csr=float(bool(r['success'])), ct=g('CT'), oc=g('OC'), hcs=g('HCS'), cfr=g('CFR'))


def load(d):
    res = defaultdict(lambda: defaultdict(dict))  # (arm, step) -> task -> seed -> record
    for f in glob.glob(f'{d}/**/look_*_*/n1_*/*/episodes.jsonl', recursive=True):
        m = re.search(r'look_([a-z_]+)_(\d+)/n1_', f)
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                if isinstance(r.get('metrics'), str):
                    r['metrics'] = ast.literal_eval(r['metrics'])
                res[(m.group(1), int(m.group(2)))][r['task']][int(r['seed'])] = r
    return res


def arm_row(D):
    row = {}
    for k in ('csr', 'oc', 'ct', 'hcs', 'cfr'):
        tm = [
            np.mean(v) for t in D for v in [[x for x in (ep_level(r)[k] for r in D[t].values()) if x is not None]] if v
        ]
        row[k] = float(np.mean(tm)) if tm else None
    rr = defaultdict(list)
    for t in TS_TASKS:
        for r in D.get(t, {}).values():
            for x in per_round(r, t).values():
                for k, v in x.items():
                    if v is not None:
                        rr[k].append(v)
    row['tsync'] = float(np.mean(rr['tsync'])) if rr['tsync'] else None
    row['rsp'] = float(np.mean(rr['rsp'])) if rr['rsp'] else None
    row['anticipated'] = float(np.mean(np.array(rr['rsp']) < 0)) if rr['rsp'] else None
    row['exe'] = float(np.mean(rr['exe'])) if rr['exe'] else None
    row['am'] = -row['rsp'] if row['rsp'] is not None else None
    row['n_rounds'] = len(rr['tsync'])
    row['n_eps'] = sum(len(v) for v in D.values())
    return row


def paired(X, Y):
    out = {}
    b = c = 0
    for t in set(X) & set(Y):
        for s in set(X[t]) & set(Y[t]):
            sx, sy = bool(X[t][s]['success']), bool(Y[t][s]['success'])
            b += sx and not sy
            c += sy and not sx
    out['csr'] = dict(n=b + c, x_only=b, y_only=c, p=mcnemar_exact(b, c))
    for k in ('tsync', 'rsp'):
        a, z = [], []
        for t in TS_TASKS:
            for s in set(X.get(t, {})) & set(Y.get(t, {})):
                x, y = per_round(X[t][s], t), per_round(Y[t][s], t)
                for rid in set(x) & set(y):
                    if x[rid][k] is not None and y[rid][k] is not None:
                        a.append(x[rid][k])
                        z.append(y[rid][k])
        a, z = np.array(a), np.array(z)
        p = wilcoxon(a, z).pvalue if len(a) > 5 and np.any(a != z) else float('nan')
        out[k] = dict(n=len(a), mean_diff=float((a - z).mean()) if len(a) else None, p=float(p))
    a, z = [], []
    for t in set(X) & set(Y):
        for s in set(X[t]) & set(Y[t]):
            x, y = ep_level(X[t][s])['ct'], ep_level(Y[t][s])['ct']
            if x is not None and y is not None:
                a.append(x)
                z.append(y)
    a, z = np.array(a), np.array(z)
    out['ct'] = dict(
        n=len(a),
        mean_diff=float((a - z).mean()) if len(a) else None,
        p=float(wilcoxon(a, z).pvalue) if len(a) > 5 and np.any(a != z) else float('nan'),
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', type=Path, required=True)
    p.add_argument('--n-expected', type=int, default=180)
    p.add_argument('--last-look', type=int, default=40000, help='sửa đổi 11: no training past 40k')
    a = p.parse_args()
    res = load(a.dir)
    looks = [s for s in sorted(P_NOM) if s <= a.last_look]
    f = lambda v, d=3: 'n/a' if v is None else f'{v:.{d}f}'
    print('| arm | step | eps | CSR | OC | CT s | HCS | CFR | TSync s | Rsp s | anticipated | exe s | AM s | rounds |')
    print('|' + '---|' * 14)
    for arm, s in sorted(res):
        r = arm_row(res[(arm, s)])
        print(
            f"| {arm} | {s // 1000}k | {r['n_eps']} | {f(r['csr'])} | {f(r['oc'])} | {f(r['ct'], 2)} | {f(r['hcs'])} | {f(r['cfr'])} | "
            f"{f(r['tsync'], 2)} | {f(r['rsp'], 2)} | {f(r['anticipated'], 2)} | {f(r['exe'], 2)} | {f(r['am'], 2)} | {r['n_rounds']} |"
        )
    print(
        '\n| comparison | look | CSR x-only / y-only (p) | TSync Δ (n, p) | Rsp Δ (n, p) | CT Δ (n, p) | p threshold |'
    )
    print('|---|---|---|---|---|---|---|')
    state = {}
    for x, y in COMPARISONS:
        ep_state = {k: dict(decided=False, at=None, verdict=None) for k in ENDPOINTS}
        for s in looks:
            X, Y = res.get((x, s)), res.get((y, s))
            if (
                not X
                or not Y
                or sum(len(v) for v in X.values()) < a.n_expected
                or sum(len(v) for v in Y.values()) < a.n_expected
            ):
                break
            pr = paired(X, Y)
            c, ts, rs, ct = pr['csr'], pr['tsync'], pr['rsp'], pr['ct']
            print(
                f"| {x} vs {y} | {s // 1000}k | {c['x_only']} / {c['y_only']} ({c['p']:.2g}) | {f(ts['mean_diff'], 2)} ({ts['n']}, {ts['p']:.2g}) | "
                f"{f(rs['mean_diff'], 2)} ({rs['n']}, {rs['p']:.2g}) | {f(ct['mean_diff'], 2)} ({ct['n']}, {ct['p']:.2g}) | {P_NOM[s]} |"
            )
            for k in ENDPOINTS:
                st = ep_state[k]
                if st['decided']:
                    continue
                pv = pr[k]['p']
                if pv == pv and pv < P_NOM[s]:
                    better = (
                        (c['x_only'] > c['y_only']) if k == 'csr' else (pr[k]['mean_diff'] < 0)
                    )  # lower TSync / Rsp is better
                    st.update(decided=True, at=s, verdict=f'{x} better' if better else f'{y} better')
                elif s == looks[-1]:
                    st.update(decided=True, at=s, verdict=f'no clear difference at {s // 1000}k')
        state[f'{x}|{y}'] = dict(
            endpoints=ep_state,
            decided=all(v['decided'] for v in ep_state.values()),
            at=max((v['at'] or 0) for v in ep_state.values()) or None,
        )
    stop = {}
    for arm in ARMS:
        mine = [v for k, v in state.items() if arm in k.split('|')]
        stop[arm] = max(v['at'] for v in mine) if all(v['decided'] for v in mine) else None
    out = dict(comparisons=state, arm_stop_step=stop, looks=looks)
    print('\n' + json.dumps(out, indent=1))
    json.dump(out, open(a.dir / 'stop_rule.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
