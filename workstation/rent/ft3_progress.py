"""27/QĐ-KT (12/12/2026): progress reporter of run_ft3_pod.sh. Every --every s it appends one snapshot to <W>/progress.log
(and overwrites <W>/progress_now.txt) with, per phase / group / task: episodes done / total and errors.
  eval phases (P1 P4 P5 P6): <W>/jobs_<phase>.txt lines 'tag|ckpt|seeds|extra|cell|args'; done = lines of episodes.jsonl
  DAgger phases (P2_pilot P2_full): <W>/jobs_<phase>.txt lines 'model|task|first_seed|n|mode'; done = report rows,
      errors = expert_failed rows + COLLECT_FAILED; also takeover / accepted counts
  P3 / P6 training: last 'step=' line of <W>/ft_<m>.log / abl_<v>.log
Errors of failed jobs: <W>/errors.txt lines '<phase> <what>'. Current phase: <W>/PHASE.
"""

import argparse
import glob
import json
import os
import time
from collections import defaultdict

TASK = {'W1linger': 'W1', 'W3contest': 'W3'}


def cell_task(cell):
    t = cell.split('_', 1)[1]
    return TASK.get(t, t)


def lines(f):
    try:
        with open(f) as h:
            return sum(1 for l in h if l.strip())
    except OSError:
        return 0


def snapshot(W, steps):
    ph = open(f'{W}/PHASE').read().strip() if os.path.exists(f'{W}/PHASE') else 'P0'
    errs = defaultdict(int)  # errors.txt: 'P2_x <model> <task>' or '<phase> <tag> <cell>'
    if os.path.exists(f'{W}/errors.txt'):
        for l in open(f'{W}/errors.txt'):
            p = l.split()
            if len(p) >= 3:
                errs[
                    (p[0], p[1], p[2])
                    if p[0].startswith('P2')
                    else (p[0], '_'.join(p[1].split('_')[:2]), cell_task(p[2]))
                ] += 1
    out = []
    jf = f'{W}/jobs_{ph}.txt'
    if ph.startswith('P2') and os.path.exists(jf):
        agg = defaultdict(lambda: dict(done=0, total=0, takeover=0, accepted=0, expert_failed=0))
        for l in open(jf):
            m, t, s0, n, mode = l.strip().split('|')
            a = agg[(m, t)]
            a['total'] += int(n)
            for f in glob.glob(f'{W}/dag/{m}/{t}_{s0}/collection_reports/*.jsonl'):
                for r in open(f):
                    if not r.strip():
                        continue
                    r = json.loads(r)
                    a['done'] += 1
                    a['takeover'] += r.get('status') in ('accepted', 'rejected', 'expert_failed')
                    a['accepted'] += r.get('status') == 'accepted'
                    a['expert_failed'] += r.get('status') == 'expert_failed'
        for (m, t), a in sorted(agg.items()):
            e = a['expert_failed'] + errs.get((ph, m, t), 0)
            out.append(
                f"phase={ph} model={m} task={t} done={a['done']}/{a['total']} takeover={a['takeover']} accepted={a['accepted']} errors={e}"
            )
    elif os.path.exists(jf) and ph in ('P1', 'P4', 'P5', 'P6'):
        agg = defaultdict(lambda: [0, 0])
        for l in open(jf):
            tag, ck, seeds, extra, cell, args = l.rstrip('\n').split('|')
            nv = len(args.split('--variants')[1].split('--')[0].split()) if '--variants' in args else 1
            k = ('_'.join(tag.split('_')[:2]), cell_task(cell))
            agg[k][1] += len(seeds.split()) * nv
            agg[k][0] += sum(lines(f) for f in glob.glob(f'{W}/ev/{tag}/{cell}/*/episodes.jsonl'))
        for (g, t), (d, n) in sorted(agg.items()):
            out.append(f'phase={ph} group={g} task={t} done={d}/{n} errors={errs.get((ph, g, t), 0)}')
    for f in sorted(glob.glob(f'{W}/ft_*.log') + glob.glob(f'{W}/abl_*.log')):
        last = None
        for l in open(f, errors='replace'):
            if l.startswith('step=') and 'loss=' in l:
                last = l.split()[0]
        if last or ph in ('P3', 'P6'):
            fin = 'TRAIN_FINISHED' in open(f, errors='replace').read()
            out.append(
                f"phase={ph} train={os.path.basename(f)[:-4]} {last or 'step=0'}/{steps} {'finished' if fin else 'running'} "
                f"errors={sum(1 for l in open(f, errors='replace') if 'Traceback' in l)}"
            )
    return ph, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--w', default='/workspace')
    p.add_argument('--every', type=int, default=60)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--once', action='store_true')
    a = p.parse_args()
    while True:
        ph, out = snapshot(a.w, a.steps)
        ts = time.strftime('%F %T')
        txt = ''.join(f'[{ts}] {l}\n' for l in out) or f'[{ts}] phase={ph} (no jobs yet)\n'
        with open(f'{a.w}/progress.log', 'a') as f:
            f.write(txt)
        with open(f'{a.w}/progress_now.txt', 'w') as f:
            f.write(txt)
        if a.once or os.path.exists(f'{a.w}/FT3_DONE'):
            break
        time.sleep(a.every)


if __name__ == '__main__':
    main()
