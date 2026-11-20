"""35/QĐ-HL B2 round 2: same definition for every model from audit_policy_reason --ticks data (per-tick TCP, attach, cake positions).
Per seed: first attach of A -> grasp offset (TCP - cake, xy mm) and cake error at grasp vs A's initial xy; release = first tick A is no longer
attached; cake error 1 s after release; TCP error at release. Needs audit_ticks.json + audit_reasons.jsonl in the run folder.
    ./run.sh -m tools.analyze_b2_ticks --run <dir> --label M0 --out <json>"""
import argparse, json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True); p.add_argument('--label', required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    T = json.loads((a.run / 'audit_ticks.json').read_text())
    R = {json.loads(l)['seed']: json.loads(l) for l in (a.run / 'audit_reasons.jsonl').read_text().splitlines() if l.strip()}
    rows = []
    for key, tk in T.items():
        seed = int(key.split('|')[2]); r = R[seed]; A = r['info']['A']; a0 = np.array(r['initial'][A][:2]) * 1000
        att = [x['att'] for x in tk]
        idx = [i for i, x in enumerate(att) if x == A]
        if not idx:
            rows.append(dict(seed=seed, A=A, note='A never attached')); continue
        g, rel = idx[0], idx[0]
        while rel + 1 < len(att) and att[rel + 1] == A: rel += 1
        rel += 1
        n_att = sum(1 for i in range(1, len(att)) if att[i] == A and att[i - 1] != A)
        cake = lambda i: np.array(tk[min(i, len(tk) - 1)]['pos'][A][:2]) * 1000
        tcp = lambda i: np.array(tk[min(i, len(tk) - 1)]['tcp'][:2]) * 1000
        rows.append(dict(seed=seed, A=A, n_attach=n_att, grasp_offset_tcp_minus_cake_mm=(tcp(g) - cake(g)).round(1).tolist(),
                         grasp_offset_norm_mm=float(np.linalg.norm(tcp(g) - cake(g))),
                         cake_err_at_release_mm=float(np.linalg.norm(cake(rel) - a0)), tcp_err_at_release_mm=float(np.linalg.norm(tcp(rel) - a0)),
                         cake_err_1s_after_mm=float(np.linalg.norm(cake(rel + 20) - a0)), cake_minus_tcp_at_release_mm=(cake(rel) - tcp(rel)).round(1).tolist(),
                         lift_carry_shift_mm=float(np.linalg.norm((cake(rel) - tcp(rel)) - (cake(g) - tcp(g))))))
    ok = [x for x in rows if 'cake_err_1s_after_mm' in x]
    med = lambda k: round(float(np.median([x[k] for x in ok])), 1)
    s = dict(label=a.label, n=len(rows), n_attached=len(ok), grasp_offset_norm_median_mm=med('grasp_offset_norm_mm'), tcp_err_release_median_mm=med('tcp_err_at_release_mm'),
             cake_err_release_median_mm=med('cake_err_at_release_mm'), cake_err_1s_after_median_mm=med('cake_err_1s_after_mm'),
             carry_shift_median_mm=med('lift_carry_shift_mm'), cake_err_1s_over_10mm=int(sum(x['cake_err_1s_after_mm'] > 10 for x in ok)))
    a.out.write_text(json.dumps(dict(summary=s, rows=rows), indent=1)); print(json.dumps(s))
    for x in rows: print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in x.items() if k != 'cake_minus_tcp_at_release_mm'})


if __name__ == '__main__':
    main()
