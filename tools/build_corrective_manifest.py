"""35/QĐ-HL B1: manifest of the corrective dataset (outputs/corrective_1120): per cell and episode the accepted flag, physics_valid,
violation text, mask window and whether the episode is learnable (accepted, not excluded). Writes MANIFEST.jsonl + MANIFEST_SUMMARY.json.
    ./run.sh -m tools.build_corrective_manifest"""
import json, glob, collections
from pathlib import Path
from intent_policy.policies.inject_mask import injected_windows

ROOT = Path(__file__).resolve().parents[1] / 'outputs/corrective_1120'


def main():
    excl = json.loads((ROOT / 'excluded.json').read_text())
    out, summ = [], {}
    for f in sorted(glob.glob(str(ROOT / 'ds_*/hrc_forecast/meta/hrc_episodes.jsonl'))):
        cell = f.split('ds_')[1].split('/')[0]
        bad = set(excl.get(cell, {}).get('seeds', []))
        rows = [json.loads(l) for l in open(f)]
        s = dict(accepted=len(rows), excluded=0, learnable=0, physics_valid=0, physics_flagged=0, violations=collections.Counter(), clean=0, clean_by_plate=collections.Counter(), all_by_plate=collections.Counter(), seeds=[], with_window=0, grades=collections.Counter())
        for r in rows:
            w = injected_windows(r, float(r['duration']) + 1.0)
            viol = sorted({v['violation'].split(' ')[0] + ' ' + v['pair'] for v in r['contact_classes'].values() if v.get('violation')})
            learn = r['accepted'] and r['seed'] not in bad
            plate = next((e.get('plate') for e in r['events'] if e['event'] == 'transport_start'), None)
            clean = bool(learn and r['physics_valid'])
            out.append(dict(cell=cell, episode_id=r['episode_id'], seed=r['seed'], accepted=r['accepted'], grade=r['quality_grade'], physics_valid=r['physics_valid'],
                            violations=viol, mask_windows=[[round(a, 2), round(b, 2)] for a, b in w], learnable=learn, excluded=r['seed'] in bad, plate=plate, clean=clean))
            s['clean'] += clean; s['clean_by_plate'][str(plate)] += clean; s['all_by_plate'][str(plate)] += 1
            s['excluded'] += r['seed'] in bad; s['learnable'] += learn; s['physics_valid'] += bool(r['physics_valid']); s['physics_flagged'] += (not r['physics_valid'])
            s['with_window'] += bool(w); s['grades'][r['quality_grade']] += 1
            for v in viol: s['violations'][v] += 1
            s['seeds'].append(r['seed'])
        s['seed_range'] = [min(s['seeds']), max(s['seeds'])]; del s['seeds']
        s['violations'] = dict(s['violations']); s['clean_by_plate'] = dict(s['clean_by_plate']); s['all_by_plate'] = dict(s['all_by_plate']); s['grades'] = dict(s['grades'])
        summ[cell] = s
    (ROOT / 'MANIFEST.jsonl').write_text('\n'.join(json.dumps(r) for r in out) + '\n')
    (ROOT / 'MANIFEST_CLEAN.jsonl').write_text('\n'.join(json.dumps(r) for r in out if r['clean']) + '\n')
    (ROOT / 'MANIFEST_SUMMARY.json').write_text(json.dumps(summ, indent=1))
    for c, s in summ.items():
        print(c, {k: v for k, v in s.items() if k != 'violations'}, s['violations'])


if __name__ == '__main__':
    main()
