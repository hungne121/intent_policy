"""33/QĐ-HL item 4b: does M* react to the dust left on the shelf? Roll the policy out on C2 until `--tick`, then predict the action
chunk from the same state with four renderings of the dust: real | none | all (48 marks of the cup) | other-8 (control: 8 different
marks left). Only the rendered pixels change (physics, state and forecast are fixed). Reports the TCP distance of each chunk to
the 'real' chunk (mm, mean over the first 10 and over all 40 steps). Read-only probe; no training.
"""
import argparse, json
from pathlib import Path
import numpy as np, torch, mujoco
from intent_policy.envs import HRCEnv, HRCEnvConfig
from intent_policy.eval.runner import load_policy, to_policy_batch
from intent_policy.shared.episode import dirt_geoms
from intent_policy.policies.forecast_token import TcpFK
from intent_policy.scenarios.c2 import SPOTS
from intent_policy.envs.hrc_env import policy_observation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True); ap.add_argument('--seed', type=int, default=300822)
    ap.add_argument('--tick', type=int, default=400); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    policy, pre, post, meta = load_policy(a.checkpoint, 10, None)
    env = HRCEnv('C2', 'nominal', HRCEnvConfig(group='N1'))
    obs, _ = env.reset(seed=a.seed, options={'task': 'C2', 'variant': 'nominal'}); policy.reset()
    fk = TcpFK(policy.config.forecast_fk_chain).to(next(policy.parameters()).device)
    with torch.no_grad():
        for _ in range(a.tick):
            act = post(policy.select_action(pre(to_policy_batch(obs, 'C2'))))
            obs, _, te, tr, _ = env.step(act[0].cpu().numpy())
            if te or tr: raise SystemExit('episode ended before the probe tick')
    ep = env.ep; m = ep.m; G = dirt_geoms(m); alpha0 = m.geom_rgba[G, 3].copy()
    cup = [np.asarray(s) for s in SPOTS['cup']]
    cupG = [g for g in G if min(np.linalg.norm(m.geom_pos[g, :2] - s) for s in cup) < .03]
    cur = [g for g in G if m.geom_rgba[g, 3] > 0]
    ONE = {g: float(m.geom_rgba[g, 3]) for g in cupG}
    full_alpha = max(ONE.values()) if ONE else 1.0
    def show(keep):
        m.geom_rgba[G, 3] = 0.
        for g in keep: m.geom_rgba[g, 3] = full_alpha
        mujoco.mj_forward(m, ep.env.data)
    def chunk(keep):
        show(keep)
        o = policy_observation(ep, env.cameras, env.image_hw)
        o['pixels'] = o['pixels']
        b = pre(to_policy_batch(o, 'C2')); bb = dict(b); bb['observation.images'] = [b[c] for c in policy.config.image_features]
        with torch.no_grad():
            ah = post(policy.model(bb)[0]).float()
        q = ah[0].to(next(policy.parameters()).device)
        return fk(q[..., :6].double()).float().cpu().numpy() * 1000.0
    clock = [g for g in G if g not in cupG]
    cur_cup = [g for g in cur if g in cupG]; cur_clock = [g for g in cur if g in clock]
    res = dict(seed=a.seed, tick=a.tick, t=a.tick * 0.05, cup_marks_left=len(cur_cup), clock_marks_left=len(cur_clock),
               tcp_at_probe=[round(float(x), 3) for x in ep.tcp()])
    base = chunk(cur)
    variants = {
        'cup_leftovers_removed (8 marks, cup clean)': cur_clock,
        'cup_fully_dusty (48 marks, as before any wipe)': cupG + cur_clock,
        'clock_dust_removed (control, 48 marks elsewhere)': cur_cup,
        'all_dust_removed': [],
    }
    for name, keep in variants.items():
        c = chunk(keep); d = np.linalg.norm(c - base, axis=-1)
        res[name] = dict(first10_mm=round(float(d[:10].mean()), 2), all40_mm=round(float(d.mean()), 2), max_mm=round(float(d.max()), 2))
    c2 = chunk(cur); res['repeat_real_mm'] = round(float(np.linalg.norm(c2 - base, axis=-1).mean()), 3)
    m.geom_rgba[G, 3] = alpha0
    (a.out / f'dust_sensitivity_{a.seed}_{a.tick}.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
