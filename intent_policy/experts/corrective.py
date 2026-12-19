"""Builders of the corrective experts for collection (32/QĐ-HL). Same set-up as tools/pilot_i{2,3}_corrective.py."""

import numpy as np
import yaml

from intent_policy.shared.sim_env import ROOT

DT = 0.05


def build(cell: dict, ep, seed: int):
    if cell['kind'] == 'i2':
        from intent_policy.experts.i2_corrective_expert import make

        return make(cell['spec'])(ep)
    from intent_policy.experts import expert_class

    cfg = yaml.safe_load((ROOT / 'configs/hrc/i3_corrective.yaml').read_text())
    spec = cfg['variants'][cell['spec']]
    ex = expert_class('I3')(ep)
    ex.inject = spec['inject']
    ex.safe_switch_lift = bool(spec.get('safe_switch_lift', False))
    ex.inject_open_ticks = int(cfg['open_ticks'])
    if spec.get('hold_s'):
        ex.inject_hold_ticks = int(round(float(np.random.default_rng(seed + 7919).uniform(*spec['hold_s'])) / DT))
    return ex


def only_grasp_sequence(reason) -> bool:
    parts = [r for r in (reason or '').split('; ') if r]
    return bool(parts) and all(r.startswith('grasp sequence') for r in parts)
