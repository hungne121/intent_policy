"""27/QĐ-KT (12/12/2026): gate for the DAgger takeover collection of run_ft3_pod.sh. Run on the pilot batch (one 8-seed chunk per
model x task) before the full collection, and again on the full collection before the merge. Exit 0 = all cells pass, 1 = at
least one cell fails (the pod script then stops and reports; it never re-collects by itself).

Per (model, task), from <dag>/<model>/<task>_*/collection_reports/*.jsonl and the accepted episodes' hrc_episodes.jsonl:
  takeovers      = accepted + rejected + expert_failed rows
  A  expert success   accepted / takeovers >= 0.40   (lowest full-round value trained on: R3 C4 194/470 = 0.41;
                                                     R2 / R3 others 0.53-1.00, outputs/hrc_ds_1_0/dag_r2_10k|dag_r3_15k/all_rows.jsonl)
  B  expert failed    expert_failed / takeovers <= 0.30   (highest in a used round: R2 I1 27/105 = 0.26)
  C  takeover excess  takeover share - (1 - CSR_val of that model on that task) <= 0.375 pilot (3 of 8 seeds) / 0.25 full.
                      Skipped when every takeover is 'failure_replay' (27/QĐ-KT #20: only failed rollouts are taken over).
                      Catches a monitor that takes over rollouts the policy would finish: R3 I1 took over 376/376 although that
                      checkpoint reached I1 17/20 on evaluation (resume expert lift-first loop, 05/12).
  L  labels, every accepted episode, zero tolerance:
     - dagger.trigger in {still, overdue, wrong_state, stall, no_progress}; for a stage trigger the limit used equals the config
       of the expert mode (stage_monitor for forecast, stage_monitor_observed for observed: the 27/QĐ-KT #14 bug)
     - expert_mode = observed for R-ACT, forecast for IA / A; observed episodes: forecast used_by_expert = 0
     - success true, recorded_frames = duration x fps (+-1), recorded_frames >= 10, all rebased event times >= 0
     - task-specific: I2 / C2 / I1 / C1 / W3 takeovers only by that task's resume expert (episode_id task = cell task)
I3 has no takeover expert: it must not appear (any I3 row = fail).
"""

import argparse
import glob
import json
import os
import sys
from collections import Counter

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRIGGERS = {'still', 'overdue', 'wrong_state', 'stall', 'no_progress', 'failure_replay'}  # failure_replay: 27/QĐ-KT #20
TH = dict(min_accept=0.40, max_expert_failed=0.30, excess={'pilot': 0.375, 'full': 0.25})


def val_csr(ev, m, t):
    n = s = 0
    for f in glob.glob(f'{ev}/val0_{m}/n1_{t}*/summary.json'):
        a = json.load(open(f))[0]['aggregated']
        n += a['n_episodes']
        s += a['n_success']
    return s / n if n else None


def check_cell(dag, m, t, stage, ev, dcfg, fps):
    rows, eps = [], []
    for d in sorted(glob.glob(f'{dag}/{m}/{t}_*')):
        if not os.path.isdir(d):
            continue
        for f in glob.glob(f'{d}/collection_reports/*.jsonl'):
            rows += [json.loads(l) for l in open(f) if l.strip()]
        for f in glob.glob(f'{d}/hrc_*/meta/hrc_episodes.jsonl'):
            eps += [json.loads(l) for l in open(f) if l.strip()]
    st = Counter(r.get('status') for r in rows)
    to = st['accepted'] + st['rejected'] + st['expert_failed']
    trig = Counter((r.get('takeover') or {}).get('trigger') for r in rows if r.get('takeover'))
    mode = 'observed' if m == 'R' else 'forecast'
    mon = dcfg['stage_monitor_observed'] if mode == 'observed' else dcfg['stage_monitor']
    errs, label_errs = [], []
    for e in eps:
        eid, dg = e.get('episode_id', '?'), e.get('dagger') or {}
        why = dg.get('why') or {}
        if eid.split('-')[1] != t:
            label_errs.append(f'{eid}: task in id != {t}')
        if dg.get('trigger') not in TRIGGERS:
            label_errs.append(f'{eid}: trigger {dg.get("trigger")}')
        if why.get('trigger') in ('overdue', 'still'):
            want = (mon['limits_s'] if why['trigger'] == 'overdue' else mon['still_s']).get(f"{t}.{why.get('stage')}")
            if want is None or abs(float(why.get('limit_s', -1)) - float(want)) > 1e-6:
                label_errs.append(f'{eid}: {why["trigger"]} limit {why.get("limit_s")} != config {mode} {want}')
        if e.get('expert_mode') != mode:
            label_errs.append(f'{eid}: expert_mode {e.get("expert_mode")} != {mode}')
        if mode == 'observed' and (e.get('forecast_validity_summary') or {}).get('used_by_expert', 0) != 0:
            label_errs.append(f'{eid}: observed expert used the forecast')
        if not e.get('success'):
            label_errs.append(f'{eid}: accepted but success false')
        n, dur = int(e.get('recorded_frames') or 0), float(e.get('duration') or 0)
        if n < 10 or abs(n - dur * fps) > 1.01:
            label_errs.append(f'{eid}: frames {n} vs duration {dur} s x {fps}')
        if any(ev_.get('t', 0) < -1e-6 for ev_ in e.get('events', [])):
            label_errs.append(f'{eid}: event before takeover')
    if rows and st['replay_diverged'] / len(rows) > 0.10:  # #20: pass 2 must reproduce pass 1 (same seed, same machine)
        errs.append(f"replay diverged {st['replay_diverged']}/{len(rows)} > 0.10")
    if len(eps) != st['accepted']:
        label_errs.append(f'accepted rows {st["accepted"]} != episodes on disk {len(eps)}')
    acc = st['accepted'] / to if to else None
    ef = st['expert_failed'] / to if to else None
    csr = val_csr(ev, m, t)
    share = to / len(rows) if rows else None
    excess = None if share is None or csr is None else share - (1 - csr)
    if t == 'I3' and rows:
        errs.append('I3 has no takeover expert but rows exist')
    exc = (dcfg.get('gate_exceptions') or {}).get(f'{m}/{t}', {})  # 28/QĐ-KT sửa đổi 4
    min_acc = float(exc.get('min_accept', TH['min_accept']))
    if to:
        if acc < min_acc:
            errs.append(f'expert success {acc:.2f} < {min_acc}')
        if ef > TH['max_expert_failed']:
            errs.append(f'expert_failed {ef:.2f} > {TH["max_expert_failed"]}')
    replay_only = bool(trig) and set(trig) <= {
        'failure_replay'
    }  # 27/QĐ-KT #20: takeovers happen only on failed rollouts by construction
    if excess is not None and excess > TH['excess'][stage] and not replay_only:
        errs.append(f'takeover share {share:.2f} - (1 - CSR_val {csr:.2f}) = {excess:.2f} > {TH["excess"][stage]}')
    if label_errs:
        errs.append(f'{len(label_errs)} label errors')
    return dict(
        model=m,
        task=t,
        seeds=len(rows),
        status=dict(st),
        takeovers=to,
        triggers=dict(trig),
        expert_success=None if acc is None else round(acc, 3),
        expert_failed=None if ef is None else round(ef, 3),
        csr_val=None if csr is None else round(csr, 3),
        takeover_share=None if share is None else round(share, 3),
        ok=not errs,
        errors=errs,
        label_errors=label_errs[:20],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dag', required=True)
    p.add_argument('--ev', required=True)
    p.add_argument('--quotas', required=True)
    p.add_argument('--stage', choices=['pilot', 'full'], required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    dcfg = yaml.safe_load(open(f'{ROOT}/configs/hrc/dagger.yaml'))
    fps = yaml.safe_load(open(f'{ROOT}/configs/hrc/collection.yaml'))['fps']
    q = json.load(open(a.quotas))
    res = [check_cell(a.dag, m, t, a.stage, a.ev, dcfg, fps) for m, tq in q.items() for t in tq]
    json.dump(dict(stage=a.stage, thresholds=TH, cells=res), open(a.out, 'w'), indent=1)
    for r in res:
        print(
            f"DAGCHECK {a.stage} {r['model']} {r['task']} {'OK' if r['ok'] else 'FAIL'} seeds={r['seeds']} takeovers={r['takeovers']} "
            f"expert_success={r['expert_success']} expert_failed={r['expert_failed']} share={r['takeover_share']} "
            f"csr_val={r['csr_val']} triggers={json.dumps(r['triggers'])} {'; '.join(r['errors'])}",
            flush=True,
        )
        for le in r['label_errors'][:5]:
            print(f'  LABEL {r["model"]} {r["task"]}: {le}', flush=True)
    sys.exit(0 if all(r['ok'] for r in res) else 1)


if __name__ == '__main__':
    main()
