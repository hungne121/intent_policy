"""40/QĐ-HL: DAgger-style takeover collection. The policy (M* 60k) drives in HRCEnv (the evaluation environment, TRAIN seeds); when the
trigger of configs/hrc/dagger.yaml fires the scripted expert (`env.expert.run()`, state-reactive for W1 / W2) takes over from that exact
state and finishes the task. Only the expert segment is recorded (RaC: human segments only); policy frames are not. The episode goes
through the same quality gate as collect.py (grade A, physics, task success). Event times are re-based to the takeover.
    ./run.sh -m tools.dagger_collect --tasks W1 W2 --n-seeds 20 --first-seed 300400 --root outputs/dagger_1122/ds
"""
import argparse, hashlib, json, time
from pathlib import Path

import numpy as np
import torch
import yaml

from intent_policy.shared.sim_env import ROOT
from intent_policy.envs.hrc_env import HRCEnv, HRCEnvConfig, CFG
from intent_policy.eval.runner import load_policy, to_policy_batch
from intent_policy.data.lerobot_recorder import LeRobotRecorder
from intent_policy.data.episode_quality import classify
from intent_policy.shared.episode import MotionStalled
from tools.collect import split_seeds, jsonable, group_variants

DT = 1.0 / CFG['fps']


def progress(task, ep):
    """Task progress counter used by the no-progress trigger: W1 cans in a receiving tray, W2 sorted blocks."""
    if task == 'W1':
        from intent_policy.scenarios.w1 import in_tray
        return sum(any(in_tray(ep, f'can{k}', t) for t in ('L', 'R')) for k in range(2))
    if task == 'W2':
        from intent_policy.scenarios.w2 import sorted_block
        return sum(bool(sorted_block(ep, i)) for i in range(6))
    if task == 'C2':                                   # dust marks left, negated so that 'more cleaned' = larger
        from intent_policy.shared.episode import marks_left
        return -int(marks_left(ep))
    raise ValueError(task)


def takeover_expert(task, env):
    """The expert that continues from the current state: W1 / W2 experts are state-reactive; C2 has a dedicated resume expert."""
    if task == 'C2':
        from intent_policy.experts.c2_resume import Expert
        return Expert(env.ep)
    return env.expert


def rebase_events(events, t0):
    return [dict(e, t=round(e['t'] - t0, 3)) for e in events if e.get('t') is not None and e['t'] >= t0 - 1e-9]


def run_seed(env, policy, pre, post, task, variant, seed, trig, rec, ckpt_name):
    policy.reset()
    obs, _ = env.reset(seed=seed, options={'task': task, 'variant': variant})
    ep = env.ep
    idle_ticks = int(round(trig['idle_s'] / DT))
    idle, anchor, gen, info, takeover, stalled = 0, None, None, {}, None, False
    last_prog, prog_t = progress(task, ep), None          # prog_t: time of the last progress, None until the first one
    while True:
        if gen is None:
            batch = pre(to_policy_batch(obs, task))
            with torch.inference_mode():
                a = post(policy.select_action(batch)).to('cpu').numpy()[0]
            obs, _, term, trunc, info = env.step(a)
            tcp = np.asarray(ep.trace[-1]['tcp'])
            if anchor is None or float(np.linalg.norm(tcp - anchor)) > trig['still_radius_m']:
                anchor, idle = tcp, 0                      # the TCP left the still region: restart the stall timer
            else:
                idle += 1
            pg = progress(task, ep)
            if pg > last_prog:
                last_prog, prog_t = pg, ep.t
            stall = idle >= idle_ticks and ep.t >= trig['min_t_s']
            # after the first progress the robot may not stay without progress longer than no_progress_s; before the first one it gets first_progress_s
            wait = ep.t - (0.0 if prog_t is None else prog_t)
            limit = trig['first_progress_s'] if prog_t is None else trig['no_progress_s']
            no_prog = wait >= limit and ep.t >= trig['min_t_s']
            if not (term or trunc) and (stall or no_prog):
                takeover = dict(t=round(ep.t, 3), tick=ep.tick, trigger='stall' if stall else 'no_progress', idle_s=round(idle * DT, 2),
                                progress=int(last_prog), attached=ep.attached_name(),
                                tcp=np.round(tcp, 4).tolist(), checkpoint=ckpt_name)
                held = ep.attached_name()
                if held is not None:        # the policy grasped it: place so that the OBJECT, not the TCP, reaches the target (grasp offset measured now)
                    from intent_policy.shared.sim_env import GRASP_DZ
                    d = ep.tcp() - ep.pos(held)
                    ep.place_offset = (float(d[0]), float(d[1]), float(d[2]) - GRASP_DZ)
                    takeover['place_offset_m'] = [round(x, 4) for x in ep.place_offset]
                ep.event('dagger_takeover', **takeover)
                ep.recorder = rec
                rec.start_episode(ep)
                gen = takeover_expert(task, env).run()
        else:
            try:
                cmd = next(gen)
            except StopIteration:
                cmd = ep.hold()
            except MotionStalled as exc:
                stalled = 'motion_stalled'
                break
            except Exception as exc:                      # e.g. the state cannot be resumed (cloth dropped): reject this episode, go on
                stalled = f'{type(exc).__name__}: {exc}'
                break
            obs, _, term, trunc, info = env.step(cmd, expert=True)
        if term or trunc:
            break
    return takeover, stalled, info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', default='outputs/train_mstar_final/060000/pretrained_model')
    p.add_argument('--tasks', nargs='+', required=True)
    p.add_argument('--n-seeds', type=int, required=True)
    p.add_argument('--first-seed', type=int, default=None)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--n-action-steps', type=int, default=10)
    p.add_argument('--device', default=None)
    a = p.parse_args()
    dcfg = yaml.safe_load((ROOT / 'configs/hrc/dagger.yaml').read_text())
    policy, pre, post, meta = load_policy(a.checkpoint, a.n_action_steps, a.device)
    ds = CFG['datasets']
    rec = LeRobotRecorder(a.root / ds['forecast'], f"local/{ds['forecast']}", CFG['fps'], CFG['cameras'], CFG['image_hw'], CFG['robot_type'])
    reports = a.root / ds['reports']; reports.mkdir(parents=True, exist_ok=True)
    rejected_root = a.root / ds['rejected']
    report = reports / f"dagger_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    done = rec.recorded_ids()
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    counts = {}
    try:
        for task in a.tasks:
            trig = dcfg['tasks'][task]
            env = HRCEnv(task, 'nominal', HRCEnvConfig(group='N1', allowed_splits=['train']))
            for variant in group_variants('N1', task):
                for seed in split_seeds('train', a.n_seeds, a.first_seed):
                    eid = f"{dcfg['group']}-{task}-{variant}-{seed}-forecast"
                    if eid in done:
                        continue
                    t0w = time.time()
                    takeover, stalled, info = run_seed(env, policy, pre, post, task, variant, seed, trig, rec, str(a.checkpoint))
                    key = (task, variant)
                    c = counts.setdefault(key, dict(seeds=0, takeover=0, accepted=0, policy_ok_no_takeover=0, policy_fail_no_takeover=0))
                    c['seeds'] += 1
                    row = dict(episode_id=eid, takeover=takeover, wall_s=round(time.time() - t0w, 1))
                    if takeover is None:                       # the policy finished (or ran out of time) without a stall: nothing to record
                        ok_pol = bool(info.get('is_success'))
                        c['policy_ok_no_takeover' if ok_pol else 'policy_fail_no_takeover'] += 1
                        row.update(status='no_takeover', policy_success=ok_pol)
                    elif stalled:
                        rec.reject(); env.ep.recorder = None
                        row.update(status='expert_failed', error=stalled)
                    else:
                        c['takeover'] += 1
                        s = dict(env.last_summary); arrays = s.pop('_arrays', None)
                        ep = env.ep
                        n_rec = rec.frames
                        grade, reasons = classify(s, n_rec, n_rec, CFG.get('quality', {}).get('review_allowed_contacts', False))
                        ok = grade == 'A' and bool(s['success'])
                        if arrays:                             # sidecar arrays start at the takeover tick (aligned with the recorded frames)
                            arrays = {k: (v[takeover['tick']:] if hasattr(v, 'shape') and len(v.shape) >= 1 and v.shape[0] == ep.tick else v) for k, v in arrays.items()}
                        md = jsonable({
                            'episode_id': eid, 'group': dcfg['group'], 'task_name': task, 'task_variant': variant, 'corrective_cell': None,
                            'task': task, 'variant': variant, 'mode': 'forecast', 'source_sha256': digest, 'contact_classes': s.get('contact_classes', {}),
                            'expert_mode': 'forecast', 'seed': seed, 'split': 'train', 'success': s['success'], 'failure_reason': s['failure_reason'],
                            'duration': round(s['duration_s'] - takeover['t'], 3), 'physics_valid': s['physics_valid'],
                            'forecast_validity_summary': s['forecast_validity_summary'], 'forecast_source': 'manicast',
                            'fault_type': None, 'fault_start': None, 'fault_end': None, 'fault_parameters': None, 'fault_checks': None,
                            'variation': s.get('variation'), 'variation_log': s.get('variation_log'),
                            'natural_forecast_error': s.get('natural_forecast_error'),
                            'expert_version': CFG['versions']['expert'], 'manicast_version': CFG['versions']['manicast'],
                            'controller_version': CFG['versions']['controller'], 'schema_version': CFG['schema_version'],
                            'dataset_version': CFG['dataset_version'], 'wall_s': round(time.time() - t0w, 1),
                            'final_positions': s['final_positions'], 'events': rebase_events(s['events'], takeover['t']),
                            'dagger': takeover, 'recorded_frames': n_rec})
                        md['accepted'] = ok; md['quality_grade'] = grade; md['reject_reasons'] = reasons
                        if ok:
                            idx = rec.accept(md, arrays); c['accepted'] += 1
                        else:
                            rec.reject(); idx = None
                            rej = rejected_root / eid; rej.mkdir(parents=True, exist_ok=True)
                            (rej / 'summary.json').write_text(json.dumps(jsonable({**s, 'reject_reasons': reasons}), indent=2) + '\n')
                        ep.recorder = None
                        row.update(status='accepted' if ok else 'rejected', grade=grade, reasons=reasons[:3], episode_index=idx, frames=n_rec, success=s['success'])
                    with report.open('a') as f:
                        f.write(json.dumps(jsonable(row)) + '\n')
                    print(json.dumps(jsonable(row)), flush=True)
            env.close()
    finally:
        rec.finalize()
        print('SUMMARY', json.dumps({f'{k[0]}/{k[1]}': v for k, v in counts.items()}), flush=True)


if __name__ == '__main__':
    main()
