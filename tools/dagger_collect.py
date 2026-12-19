"""40/QĐ-HL: DAgger-style takeover collection. The policy (M* 60k) drives in HRCEnv (the evaluation environment, TRAIN seeds); when the
trigger of configs/hrc/dagger.yaml fires the scripted expert (`env.expert.run()`, state-reactive for W1 / W2) takes over from that exact
state and finishes the task. Only the expert segment is recorded (RaC: human segments only); policy frames are not. The episode goes
through the same quality gate as collect.py (grade A, physics, task success). Event times are re-based to the takeover.
    ./run.sh -m tools.dagger_collect --tasks W1 W2 --n-seeds 20 --first-seed 300400 --root outputs/ket_qua_giai_doan_1/1_du_lieu/dagger_1122/ds
"""

import argparse
import hashlib
import json
import signal
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from intent_policy.data.episode_quality import classify
from intent_policy.data.lerobot_recorder import LeRobotRecorder
from intent_policy.envs.hrc_env import CFG, HRCEnv, HRCEnvConfig
from intent_policy.eval.runner import load_policy, to_policy_batch
from intent_policy.shared.episode import MotionStalled
from intent_policy.shared.sim_env import ROOT
from tools.collect import group_variants, jsonable, split_seeds

DT = 1.0 / CFG['fps']


def progress(task, ep):
    """Task progress counter used by the no-progress trigger."""
    if task == 'W1':
        from intent_policy.scenarios.w1 import in_tray

        return sum(any(in_tray(ep, f'can{k}', t) for t in ('L', 'R')) for k in range(2))
    if task == 'W2':
        from intent_policy.scenarios.w2 import sorted_block

        return sum(bool(sorted_block(ep, i)) for i in range(6))
    if task == 'W3':
        from intent_policy.scenarios.w3 import packed

        return sum(bool(packed(ep, i)) for i in range(6))
    if task == 'C2':  # dust marks left, negated so that 'more cleaned' = larger
        from intent_policy.shared.episode import marks_left

        return -int(marks_left(ep))
    if task == 'C4':
        from intent_policy.scenarios.c4 import sockets_of

        socks = sockets_of(ep)
        seated = sum(
            np.linalg.norm(ep.pos(f'part{i}')[:2] - socks[i]) < 0.03 and ep.pos(f'part{i}')[2] < 0.67 for i in range(3)
        )
        human_held = sum(f'part{i}' in ep.held_by_human for i in range(3))
        return int(2 * seated + human_held)
    if task == 'I1':
        from intent_policy.scenarios.i1 import COASTER_T, CUPS

        n = 0
        for r in range(3):
            co = ep.pos(f'coaster{2 - r}')
            if any(
                np.linalg.norm(ep.pos(c)[:2] - co[:2]) < 0.02
                and abs(ep.pos(c)[2] - (co[2] + COASTER_T / 2 + 0.037 + 0.008)) < 0.01
                for c in CUPS
            ):
                n += 1
        return int(n)
    if task == 'I2':
        return int(ep.attached_name() == 'cake')
    if task == 'C1':
        n = 0
        for s in ('L', 'R'):
            spread = (
                np.linalg.norm(ep.pos('cloth' + s)[:2] - ep.initial['cup' + s][:2]) < 0.035
                and ep.pos('cloth' + s)[2] < 0.65
            )
            cup_ok = (
                spread
                and np.linalg.norm(ep.pos('cup' + s)[:2] - ep.initial['cup' + s][:2]) < 0.03
                and ep.attached_name() != 'cup' + s
            )
            n += int(spread) + int(cup_ok)
        return int(n)
    raise ValueError(task)


def takeover_expert(task, env):
    """The expert that continues from the current state: W1 / W2 are state-reactive; others use resume experts."""
    if task == 'C2':
        from intent_policy.experts.c2_resume import Expert

        return Expert(env.ep)
    if task == 'W3':
        from intent_policy.experts.w3_resume import Expert

        return Expert(env.ep)
    if task == 'C4':
        from intent_policy.experts.c4_resume import Expert

        return Expert(env.ep)
    if task == 'I1':
        from intent_policy.experts.i1_resume import Expert

        return Expert(env.ep)
    if task == 'I2':
        from intent_policy.experts.i2_resume import Expert

        return Expert(env.ep, prev_expert=env.expert)
    if task == 'C1':
        from intent_policy.experts.c1_resume import Expert

        return Expert(env.ep)
    return env.expert


def rebase_events(events, t0):
    return [dict(e, t=round(e['t'] - t0, 3)) for e in events if e.get('t') is not None and e['t'] >= t0 - 1e-9]


def run_seed(
    env,
    policy,
    pre,
    post,
    task,
    variant,
    seed,
    trig,
    rec,
    ckpt_name,
    mon_cfg=None,
    review=None,
    expert_mode='forecast',
    probe=None,
    takeover_tick=None,
):
    """probe (dict): 27/QĐ-KT #20 pass 1 of failure_only. The takeover rules run but never take over; probe gets the first tick
    any rule fired ('first'), the last progress tick and the TCP of every tick. takeover_tick: pass 2, take over exactly at that
    tick (the rules are ignored); probe['tcp'] of pass 1 is the replay check."""
    policy.reset()
    frames = [] if review is not None else None
    obs, _ = env.reset(seed=seed, options={'task': task, 'variant': variant})
    ep = env.ep
    idle_ticks = int(round(trig['idle_s'] / DT))
    monitor = None
    if trig.get('monitor') == 'stages':  # 49/QĐ-HL: task-state supervisor replaces stall / no-progress
        from tools.stage_monitor import StageMonitor

        monitor = StageMonitor(task, env, mon_cfg)
    idle, anchor, gen, info, takeover, stalled = 0, None, None, {}, None, False
    last_prog, prog_t = progress(task, ep), None  # prog_t: time of the last progress, None until the first one
    drop_t = 0.0
    while True:
        if gen is None:
            batch = pre(to_policy_batch(obs, task))
            with torch.inference_mode():
                a = post(policy.select_action(batch)).to('cpu').numpy()[0]
            obs, _, term, trunc, info = env.step(a)
            if frames is not None:
                frames.append(np.asarray(env.render()).copy())
            if hasattr(env.expert, 'observe'):
                env.expert.observe()
            tcp = np.asarray(ep.trace[-1]['tcp'])
            if anchor is None or float(np.linalg.norm(tcp - anchor)) > trig['still_radius_m']:
                anchor, idle = tcp, 0  # the TCP left the still region: restart the stall timer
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
            why = None
            if monitor is not None:
                why = monitor.update(a, DT)
                if not trig.get(
                    'keep_progress_rules'
                ):  # 50/QĐ-HL: C2 keeps no-progress (the brush never taken at the handover)
                    stall = no_prog = False
            # 50/QĐ-HL (04/12/2026): C2 wrong state = the brush lies off its stand held by nobody (the expert opens only when the
            # person already holds it; the person sets it down only on the stand). Seed 300001 (R2 10k): the policy let go at the
            # return handover, the brush slipped from the person's hand onto the table at 37.6 s and the no-progress rule fired at
            # 39 s. Taken over at once, the expert picks it up again (c2_resume).
            att = ep.attached_name()
            if task == 'C2' and trig.get('drop_wrong_state_s') is not None:
                c, c0 = ep.pos('cloth'), ep.initial['cloth']
                off_stand = np.linalg.norm(c[:2] - np.asarray(c0[:2])) >= 0.03 or abs(c[2] - c0[2]) >= 0.02
                drop_t = drop_t + DT if att is None and 'cloth' not in ep.held_by_human and off_stand else 0.0
                if drop_t >= trig['drop_wrong_state_s']:
                    why = dict(trigger='wrong_state', state='dropped_brush', dropped_s=round(drop_t, 2))
            fire = not (term or trunc) and bool(stall or no_prog or why)
            if probe is not None and takeover_tick is None:  # #20 pass 1: record only
                probe.setdefault('tcp', []).append(np.round(tcp, 5).tolist())
                if pg > probe.get('last_prog_value', -1):
                    probe['last_prog_value'], probe['last_prog_tick'] = pg, ep.tick
                if fire and 'first' not in probe:
                    probe['first'] = dict(
                        tick=ep.tick,
                        t=round(ep.t, 3),
                        trigger=why['trigger'] if why else 'stall' if stall else 'no_progress',
                        **({'why': why} if why else {}),
                    )
                fire = False
            if takeover_tick is not None:  # #20 pass 2: take over at the recorded tick only
                fire = not (term or trunc) and ep.tick == takeover_tick
                if fire:
                    ref = (probe or {}).get('tcp_ref')
                    dev = None if ref is None else float(np.linalg.norm(np.asarray(ref) - tcp))
                    if dev is not None and dev > 1e-3:
                        stalled = f'replay_diverged: TCP {dev * 1000:.1f} mm from pass 1 at tick {ep.tick}'
                        break
                    why = dict(
                        (probe or {}).get('why_ref') or {},
                        trigger='failure_replay',
                        replay_tcp_dev_m=None if dev is None else round(dev, 6),
                    )
            if fire:
                kind = why['trigger'] if why else 'stall' if stall else 'no_progress'
                takeover = dict(
                    t=round(ep.t, 3),
                    tick=ep.tick,
                    trigger=kind,
                    idle_s=round(idle * DT, 2),
                    **({'why': why} if why else {}),
                    progress=int(last_prog),
                    attached=ep.attached_name(),
                    tcp=np.round(tcp, 4).tolist(),
                    checkpoint=ckpt_name,
                )
                held = ep.attached_name()
                if (
                    held is not None
                ):  # the policy grasped it: place so that the OBJECT, not the TCP, reaches the target (grasp offset measured now)
                    from intent_policy.shared.sim_env import GRASP_DZ

                    d = ep.tcp() - ep.pos(held)
                    ep.place_offset = (float(d[0]), float(d[1]), float(d[2]) - GRASP_DZ)
                    takeover['place_offset_m'] = [round(x, 4) for x in ep.place_offset]
                ep.event('dagger_takeover', **takeover)
                if hasattr(ep, 'validator') and hasattr(ep.validator, 'reset_for_takeover'):
                    ep.validator.reset_for_takeover()
                if (
                    expert_mode == 'observed'
                ):  # TTR-KT-06 L1: the reactive expert reads no forecast (BaseExpert.forecast_mode, Episode.forecast_available)
                    ep.mode = 'observed'
                ep.recorder = rec
                rec.start_episode(ep)
                gen = takeover_expert(task, env).run()
        else:
            try:
                cmd = next(gen)
            except StopIteration:
                cmd = ep.hold()
            except MotionStalled:
                stalled = 'motion_stalled'
                break
            except Exception as exc:  # e.g. the state cannot be resumed (cloth dropped): reject this episode, go on
                stalled = f'{type(exc).__name__}: {exc}'
                break
            obs, _, term, trunc, info = env.step(cmd, expert=True)
            if frames is not None:  # review clip: red frame = expert in control
                f = np.asarray(env.render()).copy()
                f[:6], f[-6:], f[:, :6], f[:, -6:] = (220, 30, 30), (220, 30, 30), (220, 30, 30), (220, 30, 30)
                frames.append(f)
        if term or trunc:
            break
    if frames:
        import imageio

        review.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(review / f'{task}_{variant}_{seed}.mp4', frames, fps=int(round(1 / DT)), macro_block_size=1)
    return takeover, stalled, info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', default='outputs/ket_qua_giai_doan_1/2_mo_hinh/Mstar_60k/060000/pretrained_model')
    p.add_argument('--tasks', nargs='+', required=True)
    p.add_argument('--n-seeds', type=int, default=0)
    p.add_argument('--first-seed', type=int, default=None)
    p.add_argument('--seed-list', type=int, nargs='+', default=None, help='Explicit list of train seeds to run')
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--n-action-steps', type=int, default=10)
    p.add_argument(
        '--max-accepted',
        type=int,
        default=None,
        help='Stop each (task, variant) once this many accepted episodes exist',
    )
    p.add_argument(
        '--variants', nargs='+', default=None, help='Optional override of variants (default: group_variants(N1, task))'
    )
    p.add_argument('--device', default=None)
    p.add_argument(
        '--review-video',
        type=Path,
        default=None,
        help='49/QĐ-HL: write a full clip per seed (policy part + expert part in a red frame) here',
    )
    p.add_argument(
        '--expert-mode',
        choices=['forecast', 'observed'],
        default='forecast',
        help='TTR-KT-06 L1 (06/12): expert mode at takeover. observed = the reactive expert of D_observed (no forecast), recorded into hrc_observed (R-ACT DAgger)',
    )
    a = p.parse_args()
    dcfg = yaml.safe_load((ROOT / 'configs/hrc/dagger.yaml').read_text())
    policy, pre, post, meta = load_policy(a.checkpoint, a.n_action_steps, a.device)
    ds = CFG['datasets']
    mode = a.expert_mode
    rec = LeRobotRecorder(
        a.root / ds[mode], f"local/{ds[mode]}", CFG['fps'], CFG['cameras'], CFG['image_hw'], CFG['robot_type']
    )
    reports = a.root / ds['reports']
    reports.mkdir(parents=True, exist_ok=True)
    rejected_root = a.root / ds['rejected']
    report = reports / f"dagger_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    done = rec.recorded_ids()
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    counts = {}
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        for task in a.tasks:
            trig = dcfg['tasks'][task]
            env = HRCEnv(task, 'nominal', HRCEnvConfig(group='N1', allowed_splits=['train']))
            variants = a.variants if a.variants else group_variants('N1', task)
            for variant in variants:
                acc_existing = sum(1 for eid_d in done if eid_d.startswith(f"{dcfg['group']}-{task}-{variant}-"))
                seeds_iter = list(a.seed_list) if a.seed_list else split_seeds('train', a.n_seeds, a.first_seed)
                for seed in seeds_iter:
                    key = (task, variant)
                    c = counts.setdefault(
                        key, dict(seeds=0, takeover=0, accepted=0, policy_ok_no_takeover=0, policy_fail_no_takeover=0)
                    )
                    if a.max_accepted is not None and acc_existing + c['accepted'] >= a.max_accepted:
                        break
                    eid = f"{dcfg['group']}-{task}-{variant}-{seed}-{mode}"
                    if eid in done:
                        continue
                    t0w = time.time()
                    # 27/QĐ-KT #14 (12/12): stage limits of the expert the takeover will use (the reactive expert starts later)
                    mon = (
                        dcfg.get('stage_monitor_observed')
                        if mode == 'observed' and dcfg.get('stage_monitor_observed')
                        else dcfg.get('stage_monitor')
                    )
                    probe = None
                    if dcfg.get('takeover', 'rules') == 'failure_only':
                        # 27/QĐ-KT #20 (12/12, HG-DAgger, Kelly et al. 2019): pass 1 = the policy alone to the end, rules only recorded;
                        # a success is not collected; a failure is replayed on the same seed and taken over at the first tick a rule fired
                        # (none fired: the last progress tick + 1 s)
                        probe = {}
                        _, _, info1 = run_seed(
                            env,
                            policy,
                            pre,
                            post,
                            task,
                            variant,
                            seed,
                            trig,
                            rec,
                            str(a.checkpoint),
                            mon,
                            None,
                            mode,
                            probe=probe,
                        )
                        if bool(info1.get('is_success')):
                            takeover, stalled, info = None, False, info1
                        else:
                            k = (
                                probe['first']['tick']
                                if 'first' in probe
                                else min(
                                    probe.get('last_prog_tick', 0) + int(round(1.0 / DT)), len(probe.get('tcp', [])) - 1
                                )
                            )
                            k = max(k, 1)
                            probe['tcp_ref'] = probe['tcp'][k - 1] if len(probe.get('tcp', [])) >= k else None
                            probe['why_ref'] = dict(
                                probe.get('first', {}).get('why') or {},
                                first_rule=probe.get('first', {}).get('trigger', 'last_progress+1s'),
                            )
                            takeover, stalled, info = run_seed(
                                env,
                                policy,
                                pre,
                                post,
                                task,
                                variant,
                                seed,
                                trig,
                                rec,
                                str(a.checkpoint),
                                mon,
                                a.review_video,
                                mode,
                                probe=probe,
                                takeover_tick=k,
                            )
                    else:
                        takeover, stalled, info = run_seed(
                            env,
                            policy,
                            pre,
                            post,
                            task,
                            variant,
                            seed,
                            trig,
                            rec,
                            str(a.checkpoint),
                            mon,
                            a.review_video,
                            mode,
                        )
                    c['seeds'] += 1
                    row = dict(episode_id=eid, takeover=takeover, wall_s=round(time.time() - t0w, 1))
                    if probe is not None:
                        row['pass1'] = dict(first=probe.get('first'), last_progress_tick=probe.get('last_prog_tick'))
                    if takeover is None and isinstance(stalled, str) and stalled.startswith('replay_diverged'):
                        c['replay_diverged'] = c.get('replay_diverged', 0) + 1
                        row.update(status='replay_diverged', error=stalled)
                    elif (
                        takeover is None
                    ):  # the policy finished (or ran out of time) without a stall: nothing to record
                        ok_pol = bool(info.get('is_success'))
                        c['policy_ok_no_takeover' if ok_pol else 'policy_fail_no_takeover'] += 1
                        row.update(status='no_takeover', policy_success=ok_pol)
                    elif stalled:
                        rec.reject()
                        env.ep.recorder = None
                        row.update(status='expert_failed', error=stalled)
                    else:
                        c['takeover'] += 1
                        s = dict(env.last_summary)
                        arrays = s.pop('_arrays', None)
                        ep = env.ep
                        if (
                            mode == 'observed'
                        ):  # TTR-KT-06 L1: only the recorded expert segment counts (the policy part ran in forecast mode, unrecorded)
                            fv = dict(s['forecast_validity_summary'])
                            seg = ep.trace[takeover['tick'] :]
                            fv.update(
                                frames=len(seg),
                                valid=int(sum(r['forecast_valid'] for r in seg)),
                                used_by_expert=int(sum(r['forecast_used'] for r in seg)),
                            )
                            s['forecast_validity_summary'] = fv
                        n_rec = rec.frames
                        grade, reasons = classify(
                            s, n_rec, n_rec, CFG.get('quality', {}).get('review_allowed_contacts', False)
                        )
                        ok = grade == 'A' and bool(s['success'])
                        if arrays:  # sidecar arrays start at the takeover tick (aligned with the recorded frames)
                            arrays = {
                                k: (
                                    v[takeover['tick'] :]
                                    if hasattr(v, 'shape') and len(v.shape) >= 1 and v.shape[0] == ep.tick
                                    else v
                                )
                                for k, v in arrays.items()
                            }
                        md = jsonable(
                            {
                                'episode_id': eid,
                                'group': dcfg['group'],
                                'task_name': task,
                                'task_variant': variant,
                                'corrective_cell': None,
                                'task': task,
                                'variant': variant,
                                'mode': mode,
                                'source_sha256': digest,
                                'contact_classes': s.get('contact_classes', {}),
                                'expert_mode': mode,
                                'seed': seed,
                                'split': 'train',
                                'success': s['success'],
                                'failure_reason': s['failure_reason'],
                                'duration': round(s['duration_s'] - takeover['t'], 3),
                                'physics_valid': s['physics_valid'],
                                'forecast_validity_summary': s['forecast_validity_summary'],
                                'forecast_source': 'manicast',
                                'fault_type': None,
                                'fault_start': None,
                                'fault_end': None,
                                'fault_parameters': None,
                                'fault_checks': None,
                                'variation': s.get('variation'),
                                'variation_log': s.get('variation_log'),
                                'variation_v2': ((s.get('human_plan_evaluator_only') or {}).get('layout') or {}).get(
                                    'vspec'
                                ),
                                'natural_forecast_error': s.get('natural_forecast_error'),
                                'expert_version': CFG['versions']['expert'],
                                'manicast_version': CFG['versions']['manicast'],
                                'controller_version': CFG['versions']['controller'],
                                'schema_version': CFG['schema_version'],
                                'dataset_version': CFG['dataset_version'],
                                'wall_s': round(time.time() - t0w, 1),
                                'final_positions': s['final_positions'],
                                'events': rebase_events(s['events'], takeover['t']),
                                'dagger': takeover,
                                'recorded_frames': n_rec,
                            }
                        )
                        md['accepted'] = ok
                        md['quality_grade'] = grade
                        md['reject_reasons'] = reasons
                        if ok:
                            idx = rec.accept(md, arrays)
                            c['accepted'] += 1
                        else:
                            rec.reject()
                            idx = None
                            rej = rejected_root / eid
                            rej.mkdir(parents=True, exist_ok=True)
                            (rej / 'summary.json').write_text(
                                json.dumps(jsonable({**s, 'reject_reasons': reasons}), indent=2) + '\n'
                            )
                        ep.recorder = None
                        row.update(
                            status='accepted' if ok else 'rejected',
                            grade=grade,
                            reasons=reasons[:3],
                            episode_index=idx,
                            frames=n_rec,
                            success=s['success'],
                        )
                    with report.open('a') as f:
                        f.write(json.dumps(jsonable(row)) + '\n')
                    print(json.dumps(jsonable(row)), flush=True)
            env.close()
    finally:
        rec.finalize()
        print('SUMMARY', json.dumps({f'{k[0]}/{k[1]}': v for k, v in counts.items()}), flush=True)


if __name__ == '__main__':
    main()
