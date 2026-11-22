"""37/QĐ-HL gate C: paired closed-loop comparison of two evaluated models on the same validation seeds (tools.eval_policy episodes).
Per condition (task, variant): n paired seeds, success rate of A and B, discordant pairs, exact McNemar p (two-sided binomial on the
discordant pairs), paired bootstrap 95 % CI of the rate difference (B - A); macro over conditions (each condition one vote). Also
physics-valid and observable-violation counts. No selection, no test split.
    ./run.sh -m tools.gate_c_paired --a <eval dir> --la base --b <eval dir> --lb E2 [--md out.md]"""
import argparse, glob, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np


def load(d: Path, step: int | None):
    rows = {}
    for f in glob.glob(str(d / '**/episodes.jsonl'), recursive=True):
        for l in open(f):
            r = json.loads(l)
            if r.get('forecast_condition', 'true') != 'true' or (step is not None and r['step'] != step):
                continue
            rows[(r['task'], r['variant'], int(r['seed']))] = r
    return rows


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--a', type=Path, required=True); ap.add_argument('--la', required=True)
    ap.add_argument('--b', type=Path, required=True); ap.add_argument('--lb', required=True)
    ap.add_argument('--step-a', type=int); ap.add_argument('--step-b', type=int); ap.add_argument('--md', type=Path)
    x = ap.parse_args()
    A, B = load(x.a, x.step_a), load(x.b, x.step_b)
    keys = sorted(set(A) & set(B))
    conds = sorted({(t, v) for t, v, _ in keys})
    rng = np.random.default_rng(0)
    lines = [f'| condition | n | {x.la} | {x.lb} | diff | 95 % CI (paired bootstrap) | {x.la} only | {x.lb} only | McNemar p |', '|---|---|---|---|---|---|---|---|---|']
    per = {}
    for t, v in conds:
        ks = [k for k in keys if k[0] == t and k[1] == v]
        a = np.array([A[k]['success'] for k in ks], float); b = np.array([B[k]['success'] for k in ks], float)
        d = b - a
        bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
        per[(t, v)] = (a, b)
        lines.append(f'| {t} {v} | {len(ks)} | {a.mean():.2f} | {b.mean():.2f} | {d.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | {n10} | {n01} | {mcnemar_p(n10, n01):.3f} |')
    # macro: each condition one vote, resample seeds inside every condition
    ma = np.mean([a.mean() for a, b in per.values()]); mb = np.mean([b.mean() for a, b in per.values()])
    bs = []
    for _ in range(4000):
        bs.append(np.mean([(lambda i: (b[i] - a[i]).mean())(rng.integers(0, len(a), len(a))) for a, b in per.values()]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    lines.append(f'| **macro ({len(per)} conditions)** | {len(keys)} | {ma:.2f} | {mb:.2f} | {mb - ma:+.2f} | [{lo:+.2f}, {hi:+.2f}] | | | |')
    pv = lambda R: (sum(1 for k in keys if R[k].get('physics_valid')), sum(1 for k in keys if R[k].get('observable_violations')))
    lines += ['', f'physics_valid episodes: {x.la} {pv(A)[0]}/{len(keys)}, {x.lb} {pv(B)[0]}/{len(keys)}; episodes with observable violations: {x.la} {pv(A)[1]}, {x.lb} {pv(B)[1]}']
    out = '\n'.join(lines); print(out)
    if x.md:
        x.md.write_text(out + '\n')


if __name__ == '__main__':
    main()
