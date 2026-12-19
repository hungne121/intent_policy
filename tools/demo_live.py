"""Live demo (13/12/2026, product check): pick a task, the MuJoCo window shows the scene ready, then a trigger starts the task and
the learned policy runs closed loop in real time, exactly the evaluation path (HRCEnv + intent_policy.eval.runner policy).

Trigger: SPACE in the viewer window (or ENTER in the terminal). After the episode the result (success, CT, TSync, Rsp, ...) is
printed; SPACE again = next seed of the same task, Q / closing the window = quit.

  ./run.sh -m tools.demo_live --task I2                                   # IA-ACT R3A (ours), seed 300900, N1
  ./run.sh -m tools.demo_live --task I3 --group N6 --variant switch_after_commit
  ./run.sh -m tools.demo_live --task C1 --group N5 --fault-type spatial_fault
  ./run.sh -m tools.demo_live --task W1 --checkpoint <other pretrained_model> --forecast-condition masked
Models of the main table: configs/demo_models.yaml (name -> checkpoint).
"""

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = yaml.safe_load((ROOT / 'configs/demo_models.yaml').read_text())


class _NoViewer:  # --smoke: same loop without a window
    def is_running(self):
        return True

    def sync(self):
        pass

    def close(self):
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', required=True, choices=['I1', 'I2', 'I3', 'C1', 'C2', 'C3', 'W1', 'W2', 'W3'])
    p.add_argument('--variant', default='nominal')
    p.add_argument('--group', default='N1', choices=['N1', 'N5', 'N6', 'N7'])
    p.add_argument('--fault-type', default=None)
    p.add_argument('--seed', type=int, default=300900, help='test split 300900-300999 (val 300800-300899)')
    p.add_argument('--model', default='ours', choices=sorted(MODELS), help='configs/demo_models.yaml')
    p.add_argument('--checkpoint', default=None, help='overrides --model')
    p.add_argument('--forecast-condition', default='true', choices=['true', 'masked'])
    p.add_argument('--n-action-steps', type=int, default=10, help='main table: 10')
    p.add_argument(
        '--speed', type=float, default=1.0, help='1.0 = real time (20 Hz); the policy may be slower on a laptop'
    )
    p.add_argument('--device', default=None)
    p.add_argument('--smoke', action='store_true', help='test only: no window, start at once, one episode')
    p.add_argument(
        '--camera',
        default='front_oblique',
        help="viewer opens on this scene camera (configs/hrc/collection.yaml); 'free' = MuJoCo default",
    )
    p.add_argument(
        '--autostart',
        action='store_true',
        help='window shown, start after 2 s without a key, one episode, close 3 s after the end',
    )
    a = p.parse_args()

    import mujoco
    import mujoco.viewer
    import torch

    from intent_policy.envs import HRCEnv, HRCEnvConfig
    from intent_policy.eval.runner import ForecastSubstitute, load_policy, to_policy_batch
    from intent_policy.shared.sim_env import DT

    ck = a.checkpoint or str(ROOT / MODELS[a.model]['checkpoint'])
    policy, pre, post, meta = load_policy(ck, a.n_action_steps, a.device)
    print(
        f"model {meta['model']} step {meta['step']} ({ck}), n_action_steps {a.n_action_steps}, forecast {a.forecast_condition}"
    )
    env = HRCEnv(
        a.task, a.variant, HRCEnvConfig(group=a.group, fault_type=a.fault_type, allowed_splits=['val', 'test'])
    )
    fe = getattr(policy, 'forecast_encoder', None)

    keys = queue.Queue()
    threading.Thread(target=lambda: [keys.put('space') for _ in iter(sys.stdin.readline, '')], daemon=True).start()

    def on_key(k):
        if k == 32:
            keys.put('space')
        elif k in (ord('Q'), ord('q')):
            keys.put('quit')

    seed = a.seed
    opts = lambda: {
        'task': a.task,
        'variant': a.variant,
        **({} if a.fault_type is None else {'fault_type': a.fault_type}),
    }
    while True:
        obs, _ = env.reset(seed=seed, options=opts())  # each episode builds its own scene (layout) -> its own viewer
        viewer = _NoViewer() if a.smoke else mujoco.viewer.launch_passive(env.ep.m, env.ep.d, key_callback=on_key)
        if (
            not a.smoke and a.camera != 'free'
        ):  # open on a scene camera, not behind the person; ESC in the viewer frees it
            cid = mujoco.mj_name2id(env.ep.m, mujoco.mjtObj.mjOBJ_CAMERA, a.camera)
            if cid >= 0:
                with viewer.lock():
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    viewer.cam.fixedcamid = cid
        if a.smoke:
            keys.put('space')
        if a.autostart:
            threading.Timer(2.0, lambda: keys.put('space')).start()
        print(
            f'\n[{a.task} {a.variant} {a.group} seed {seed}] scene ready - press SPACE (viewer) or ENTER (terminal) to start, Q to quit'
        )
        cmd = None
        while viewer.is_running() and cmd is None:
            viewer.sync()
            time.sleep(0.03)
            try:
                cmd = keys.get_nowait()
            except queue.Empty:
                pass
        if cmd != 'space':
            viewer.close()
            break
        policy.reset()
        sub = None if fe is None else ForecastSubstitute('masked', fe.key, fe.valid_key)
        t_wall, info = time.time(), {}
        for i in range(env.max_episode_steps + 1):
            batch = pre(to_policy_batch(obs, a.task))
            if sub is not None:
                bm = sub(batch)
                if a.forecast_condition == 'masked':
                    batch = bm
            with torch.inference_mode():
                act = post(policy.select_action(batch)).to('cpu').numpy()[0]
            obs, _, te, tr, info = env.step(act)
            viewer.sync()
            lag = t_wall + (i + 1) * DT / a.speed - time.time()
            if lag > 0:
                time.sleep(lag)
            if te or tr or not viewer.is_running():
                break
        rec = info.get('episode') or {}
        rounds = (rec.get('metrics') or {}).get('rounds') or []
        print(
            f"result: success {rec.get('success')} ({rec.get('failure_reason')}), CT {rec.get('ct_s')} s, duration {rec.get('duration_s')} s, "
            f"grade {rec.get('grade')}, min robot-person {rec.get('min_robot_person_m')} m, wall {time.time() - t_wall:.1f} s"
        )
        for r in rounds:
            th, trr, tt, tp = r.get('t_H_ready'), r.get('t_R_ready'), r.get('t_trigger'), r.get('t_response')
            print(
                f"  round {r.get('round_id')} {r.get('step')}: TSync {None if th is None or trr is None else round(abs(trr - th), 2)} s, "
                f"Rsp {None if tt is None or tp is None else round(tp - tt, 2)} s"
            )
        if a.smoke:
            break
        if a.autostart:
            t_end = time.time() + 3.0
            while viewer.is_running() and time.time() < t_end:
                viewer.sync()
                time.sleep(0.03)
            viewer.close()
            break
        print('SPACE / ENTER = next seed, Q = quit')
        cmd = None
        while viewer.is_running() and cmd is None:
            viewer.sync()
            time.sleep(0.03)
            try:
                cmd = keys.get_nowait()
            except queue.Empty:
                pass
        viewer.close()
        if cmd != 'space':
            break
        seed += 1
    env.close()


if __name__ == '__main__':
    main()
