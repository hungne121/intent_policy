"""W3 expert that RESUMES from a mid-episode state (DAgger takeover).
W3 already uses the state-reactive PredictiveAvoider; the only adjustment needed
is picking the next free slot in the robot's box from actual item positions
rather than counting `robot_packed` events (which the policy does not emit).
"""

import numpy as np

from intent_policy.experts.w3_expert import Expert as W3Expert
from intent_policy.scenarios.w3 import ITEM_Z, SLOTS, box_xy, packed
from intent_policy.shared.predictive_avoidance import pick_op, place_op
from intent_policy.shared.sim_env import GRASP_DZ, TRAVEL_Z, robot_reaches


class Expert(W3Expert):
    def _next_free_slot(self, held):
        ep = self.ep
        bxy = box_xy(ep, 'robot')
        others = [ep.pos(f'item{i}')[:2] for i in range(6) if f'item{i}' != held]
        for k, s in enumerate(SLOTS):
            xy = bxy + np.asarray(s, float)
            if all(np.linalg.norm(p - xy) > 0.035 for p in others):
                return k
        return min(sum(1 for e in ep.events if e['event'] == 'robot_packed'), len(SLOTS) - 1)

    def operations(self):
        ep = self.ep
        held = ep.attached_name()
        if held is not None:
            k = self._next_free_slot(held)
            return [
                place_op(
                    ep,
                    f'place:{held}',
                    np.r_[box_xy(ep, 'robot') + SLOTS[k], ITEM_Z + 0.024],
                    TRAVEL_Z,
                    {'name': 'robot_packed', 'item': held},
                    claim=held,
                )
            ]
        ep.place_offset = (0.0, 0.0, 0.0)
        return [
            pick_op(ep, f'item{i}', TRAVEL_Z, GRASP_DZ)
            for i in range(6)
            if robot_reaches(ep.pos(f'item{i}')) and not packed(ep, i) and f'item{i}' not in ep.held_by_human
        ]
