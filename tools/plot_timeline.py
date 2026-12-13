"""13/12/2026 (plan §4.2): collaboration timeline of R-ACT-FT, A-ACT-FT and IA-ACT R3A on the same episode (task + seed where all
three succeed), from traced eval runs (tools.eval_policy --trace). Per panel: robot TCP speed and human palm speed [m/s] over
time, with the round milestones of the metric record: cue onset (t_cue_onset), robot useful response (t_response), person
ready (t_H_ready), robot ready (t_R_ready). Small multiples: rows = models, columns = tasks; one y scale per column.

  ./run.sh -m tools.plot_timeline --runs outputs/official/thuc_nghiem/timeline_runs --out outputs/official/thuc_nghiem/fig_timeline.png
"""
import argparse, ast, glob, json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

MODELS = [('R-ACT-FT', 'R-ACT (ACT gốc)'), ('A-ACT-FT', 'A-ACT'), ('IA-ACT_R3A', 'IA-ACT')]
CASES = [('C1', 'C1_s300803', 300803), ('I3', 'I3', 300800)]
ROBOT, HUMAN, INK, MUTED = '#2a78d6', '#eb6834', '#2b2b2b', '#8a8a85'
MARKS = [('t_cue_onset', 'cue', ':'), ('t_response', 'robot phản hồi', '--'), ('t_H_ready', 'người xong', '-.'), ('t_R_ready', 'robot xong', '-')]


def speed(xyz, t):
    v = np.r_[0., np.linalg.norm(np.diff(xyz, axis=0), axis=1) / np.diff(t)]
    k = np.ones(5) / 5
    return np.convolve(v, k, mode='same')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    fig, axes = plt.subplots(len(MODELS), len(CASES), figsize=(12, 7.5), sharex='col', squeeze=False)
    for j, (task, folder, seed) in enumerate(CASES):
        ymax = 0.
        for i, (m, label) in enumerate(MODELS):
            ax = axes[i][j]
            npz = glob.glob(str(a.runs / f'{m}_{folder}/**/trajectories/{task}_nominal_{seed}_true.npz'), recursive=True)
            epf = glob.glob(str(a.runs / f'{m}_{folder}/**/episodes.jsonl'), recursive=True)
            if not npz or not epf:
                ax.text(.5, .5, 'không có trace', ha='center', transform=ax.transAxes, color=MUTED); continue
            d = np.load(npz[0]); rec = json.loads(open(epf[0]).readline())
            met = rec['metrics'] if isinstance(rec['metrics'], dict) else ast.literal_eval(rec['metrics'])
            n = int(round((rec.get('duration_s') or d['t'][-1]) / (d['t'][1] - d['t'][0]))) + 1
            t = d['t'][:n]; vr, vh = speed(d['tcp'][:n], t), speed(d['palm'][:n], t)
            ymax = max(ymax, float(np.percentile(np.r_[vr, vh], 99.5)))
            ax.plot(t, vh, color=HUMAN, lw=2, label='tay người')
            ax.plot(t, vr, color=ROBOT, lw=2, label='robot (TCP)')
            for ro in met.get('rounds', []):
                for key, name, ls in MARKS:
                    v = ro.get(key)
                    if v is not None:
                        ax.axvline(float(v), color=MUTED, ls=ls, lw=1.2)
            r0 = (met.get('rounds') or [{}])[0]
            th, tr, tt, tp = (r0.get(k) for k in ('t_H_ready', 't_R_ready', 't_trigger', 't_response'))
            info = []
            if tp is not None and tt is not None:
                info.append(f'Rsp {tp - tt:+.2f} s')
            if th is not None and tr is not None:
                info.append(f'TSync {abs(tr - th):.2f} s')
            info.append(f"CT {rec.get('ct_s')} s")
            ax.set_title(f'{label} — {task} seed {seed}: ' + ', '.join(info), fontsize=9.5, color=INK, loc='left')
            ax.grid(axis='y', color='#e6e6e3', lw=.8); ax.set_axisbelow(True)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=MUTED, labelsize=8)
            if j == 0:
                ax.set_ylabel('tốc độ (m/s)', fontsize=9, color=INK)
        for i in range(len(MODELS)):
            axes[i][j].set_ylim(0, ymax * 1.08)
        axes[-1][j].set_xlabel('thời gian (s)', fontsize=9, color=INK)
    h = [plt.Line2D([], [], color=HUMAN, lw=2), plt.Line2D([], [], color=ROBOT, lw=2)] + \
        [plt.Line2D([], [], color=MUTED, ls=ls, lw=1.2) for _, _, ls in MARKS]
    fig.legend(h, ['tay người', 'robot (TCP)'] + [n for _, n, _ in MARKS], loc='upper center', ncol=6, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .95))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=160)
    print('saved', a.out)


if __name__ == '__main__':
    main()
