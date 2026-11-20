"""32/QĐ-HL item 2: on real corrective episodes, list the injected window and the phases inside / right after it.
    ./run.sh -m tools.check_inject_mask --out outputs/diag/phase3_1120/inject_mask [--seeds 300820 300821]
"""
import argparse, json
from pathlib import Path
from collections import Counter
from intent_policy.shared.manicast_adapter import load_predictor
from intent_policy.policies.inject_mask import injected_windows
from tools import pilot_i2_corrective as p2, pilot_i3_corrective as p3

CASES = [('I2', 'recover'), ('I3', 's1_fixed', 'switch_before_commit'), ('I3', 's1_fixed', 'switch_after_commit'), ('I3', 's2_fixed', 'switch_before_commit')]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[300820, 300821, 300822])
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); pred = load_predictor(); rows = []
    for c in CASES:
        for seed in a.seeds:
            if c[0] == 'I2':
                _, s = p2.run(seed, c[1], 'forecast', pred, rest_lean_free=True)
            else:
                _, s = p3.run(seed, c[1], 'forecast', pred, rest_lean_free=True, task_variant=c[2])
            meta = {'events': s['events']}; W = injected_windows(meta, s['duration_s'])
            ph = [(e['t'], e.get('phase')) for e in s['events'] if e['event'] == 'phase']
            inside, after = [], []
            for lo, hi in W:
                inside += [n for t, n in ph if lo - 1e-6 <= t <= hi + 1e-6]
                after += [n for t, n in ph if hi < t <= hi + 1.0]
            ev = [e['event'] for e in s['events'] if e['event'].startswith('inject') or e['event'] in ('wrong_cake_attached', 'grasp_not_attached')]
            row = dict(case='/'.join(c), seed=seed, success=s['success'], windows=[(round(a_, 2), round(b, 2)) for a_, b in W], masked_s=round(sum(b - a_ for a_, b in W), 2),
                       dur=round(s['duration_s'], 1), n_events=Counter(ev), phases_in=inside, phases_after=after)
            rows.append(row); print(json.dumps(row), flush=True)
    (a.out / 'inject_mask_check.json').write_text(json.dumps(rows, indent=1, default=dict))


if __name__ == '__main__':
    main()
