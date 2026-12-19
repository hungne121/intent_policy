"""14/12/2026: CT, TSync, Rsp of the expert demonstrations (D_forecast = early expert, D_observed = reactive expert),
from replays of the recorded actions through HRCEnv (tools/rescore_dataset.py, which stores info['episode'] metrics).
Same metric definitions as the policy tables (tools/std_stop_rule.arm_row, 22-25/QĐ-KT). Paired by (task, seed).

  ./run.sh -m tools.expert_timing outputs/hrc_ds_1_0/std_set_1213/timing_1214
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np

from tools.std_stop_rule import arm_row, paired

TASKS = ['I1', 'I2', 'I3', 'C1', 'C2', 'C3', 'W1', 'W2', 'W3']


def load(f):
    X = collections.defaultdict(dict)
    for l in open(f):
        r = json.loads(l)
        if r.get('metrics') is None:
            continue
        X[r['task']][int(r['seed'])] = r
    return X


def main():
    d = Path(sys.argv[1])
    F, O = load(d / 'D_forecast.jsonl'), load(d / 'D_observed.jsonl')
    rows = []
    for t in TASKS + ['all']:
        sel = TASKS if t == 'all' else [t]
        f = {k: F[k] for k in sel if k in F}
        o = {k: O[k] for k in sel if k in O}
        if not f or not o:
            continue
        rf, ro, p = arm_row(f), arm_row(o), paired(f, o)
        rows.append(
            dict(
                task=t,
                n=sum(len(v) for v in f.values()),
                csr_early=rf['csr'],
                csr_reactive=ro['csr'],
                ct_early=rf['ct'],
                ct_reactive=ro['ct'],
                ct_diff=p['ct']['mean_diff'],
                ct_n=p['ct']['n'],
                tsync_early=rf['tsync'],
                tsync_reactive=ro['tsync'],
                tsync_diff=p['tsync']['mean_diff'],
                rsp_early=rf['rsp'],
                rsp_reactive=ro['rsp'],
                rsp_diff=p['rsp']['mean_diff'],
            )
        )
    out = d / 'expert_timing.csv'
    keys = list(rows[0])
    with open(out, 'w') as fh:
        fh.write(','.join(keys) + '\n')
        for r in rows:
            fh.write(
                ','.join(
                    ''
                    if r[k] is None or (isinstance(r[k], float) and np.isnan(r[k]))
                    else (f'{r[k]:.3f}' if isinstance(r[k], float) else str(r[k]))
                    for k in keys
                )
                + '\n'
            )
    print(open(out).read())


if __name__ == '__main__':
    main()
