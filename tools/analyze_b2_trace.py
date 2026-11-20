"""35/QĐ-HL B2: where does the A-return error of I3 switch_after_commit come from? From eval_policy --trace rollouts:
  grasp TCP, release TCP, FK of the executed joint action at the release tick (controller tracking), FK of the predicted chunk step that
  is executed at the release tick (chunk target), and the true-vs-masked forecast chunk difference there. Errors are vs A's real initial
  xy (jitter included) and vs the nominal tray slot (no jitter) in mm. Release = end of the first closed-gripper interval >= 1 s.
    ./run.sh -m tools.analyze_b2_trace --run <dir with trajectories/> --label M-star --out <json>"""
import argparse, glob, json
from pathlib import Path
import numpy as np
import torch
from intent_policy.policies.forecast_token import TcpFK, ur3e_tcp_chain
from intent_policy.scenarios import i3
from intent_policy.scenarios.layout import make


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True); p.add_argument('--label', required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--masked-run', type=Path, default=None)
    a = p.parse_args()
    fk = TcpFK(ur3e_tcp_chain()).double()
    f3 = lambda q: fk(torch.as_tensor(np.asarray(q, float)[..., :6].reshape(-1, 6))).numpy().reshape(*np.asarray(q).shape[:-1], 3) * 1000.0
    nominal = make('I3')[1]
    rows = []
    for f in sorted(glob.glob(str(a.run / 'trajectories/*.npz'))):
        seed = int(Path(f).stem.split('_')[-2]); d = np.load(f)
        _, pos, _, info = i3.build(seed, 'switch_after_commit')
        A = info['A']; a0 = np.array(pos[A][:2]) * 1000; an = np.array(nominal[A][:2]) * 1000
        g = d['action_exec'][:, 6]; closed = g < 0.04
        edges = np.flatnonzero(np.diff(np.r_[0, closed.astype(int), 0]))
        iv = [(s, e) for s, e in zip(edges[::2], edges[1::2]) if e - s >= 20]
        if not iv:
            rows.append(dict(seed=seed, A=A, note='no closed interval >= 1 s')); continue
        s, r = iv[0]
        tcp = d['tcp'] * 1000
        row = dict(seed=seed, A=A, grasp_tick=int(s), release_tick=int(r),
                   grasp_err_xy_mm=(tcp[s, :2] - a0).round(1).tolist(), release_err_xy_mm=(tcp[min(r, len(tcp) - 1), :2] - a0).round(1).tolist(),
                   release_err_vs_nominal_slot_mm=(tcp[min(r, len(tcp) - 1), :2] - an).round(1).tolist(),
                   jitter_xy_mm=(a0 - an).round(1).tolist())
        row['release_err_norm_mm'] = float(np.linalg.norm(row['release_err_xy_mm']))
        ex = f3(d['action_exec'][max(r - 1, 0)])                         # command targets at the last closed tick
        row['controller_track_err_mm'] = float(np.linalg.norm(ex - tcp[max(r - 1, 0)]))
        row['cmd_target_err_xy_mm'] = (ex[:2] - a0).round(1).tolist()
        if 'fire_tick' in d.files:
            ft = d['fire_tick']; fi = int(np.searchsorted(ft, max(r - 1, 0), side='right') - 1)
            k = int(max(r - 1, 0) - ft[fi])
            if 0 <= k < d['chunk_executed'].shape[1]:
                ce, cm = f3(d['chunk_executed'][fi, k]), f3(d['chunk_masked'][fi, k])
                row['chunk_step_err_xy_mm'] = (ce[:2] - a0).round(1).tolist()
                row['true_vs_masked_chunk_mm'] = float(np.linalg.norm(ce - cm))
        rows.append(row)
    ok = [r for r in rows if 'release_err_norm_mm' in r]
    summ = dict(label=a.label, n=len(rows), n_with_release=len(ok),
                release_err_median_mm=float(np.median([r['release_err_norm_mm'] for r in ok])) if ok else None,
                release_err_over_10mm=int(sum(r['release_err_norm_mm'] > 10 for r in ok)),
                controller_track_err_median_mm=float(np.median([r['controller_track_err_mm'] for r in ok])) if ok else None)
    if any('true_vs_masked_chunk_mm' in r for r in ok):
        summ['true_vs_masked_chunk_median_mm'] = float(np.median([r['true_vs_masked_chunk_mm'] for r in ok if 'true_vs_masked_chunk_mm' in r]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(summary=summ, rows=rows), indent=1))
    print(json.dumps(summ))
    for r in rows: print({k: v for k, v in r.items() if k in ('seed', 'A', 'grasp_err_xy_mm', 'release_err_xy_mm', 'release_err_vs_nominal_slot_mm', 'jitter_xy_mm', 'controller_track_err_mm', 'chunk_step_err_xy_mm', 'true_vs_masked_chunk_mm', 'note')})


if __name__ == '__main__':
    main()
