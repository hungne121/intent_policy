"""35/QĐ-HL B3: C2 sweep height. Per low-cloth segment (cloth attached, cloth z < 0.66 m): cloth z, TCP z, commanded TCP z (FK of the executed
joint action of the same tick), tracking gap (TCP - command), dust marks left at segment end. Wipe threshold: cloth z <= 0.641 (c2 rule).
    ./run.sh -m tools.analyze_b3_c2 --run <dir with audit_ticks.json and trajectories/> --out <json>"""
import argparse, glob, json
from pathlib import Path
import numpy as np, torch
from intent_policy.policies.forecast_token import TcpFK, ur3e_tcp_chain


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True); p.add_argument('--out', type=Path, required=True); a = p.parse_args()
    fk = TcpFK(ur3e_tcp_chain()).double()
    T = json.loads((a.run / 'audit_ticks.json').read_text()); res = {}
    for key, tk in T.items():
        seed = int(key.split('|')[2]); f = glob.glob(str(a.run / f'**/C2_nominal_{seed}_true.npz'), recursive=True)[0]
        d = np.load(f); cmd = fk(torch.as_tensor(d['action_exec'][:, :6])).numpy()
        n = min(len(tk), len(cmd)); low = [i for i in range(n) if tk[i]['att'] == 'cloth' and tk[i]['pos']['cloth'][2] < 0.66]
        segs, cur = [], []
        for i in low:
            if cur and i - cur[-1] > 10: segs.append(cur); cur = []
            cur.append(i)
        if cur: segs.append(cur)
        rows = []
        for s in segs:
            if len(s) < 10: continue
            cz = np.array([tk[i]['pos']['cloth'][2] for i in s]); tz = np.array([tk[i]['tcp'][2] for i in s]); cz_cmd = cmd[s, 2]
            rows.append(dict(t0=tk[s[0]]['t'], t1=tk[s[-1]]['t'], cloth_z_median=round(float(np.median(cz)), 4), cloth_z_min=round(float(cz.min()), 4),
                             frac_ticks_cloth_le_0641=round(float((cz <= 0.641).mean()), 2), tcp_z_median=round(float(np.median(tz)), 4),
                             cmd_z_median=round(float(np.median(cz_cmd)), 4), track_gap_z_mm=round(float(np.median(tz - cz_cmd)) * 1000, 1),
                             cloth_minus_tcp_z_mm=round(float(np.median(cz - tz)) * 1000, 1), dust_start=tk[s[0]]['dust'], dust_end=tk[s[-1]]['dust']))
        res[seed] = rows
        print(seed, 'segments', len(rows)); [print('  ', r) for r in rows]
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
