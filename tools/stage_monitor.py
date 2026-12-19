"""49/QĐ-HL (03/12/2026): task-state supervisor for DAgger takeover, the scripted stand-in for the human in HG-DAgger
(Kelly et al. 2019). It watches only observable world state and events (the same ones the scripted person reacts to) and
says when the policy has left the expert's behaviour:

  overdue: a task stage the robot is responsible for (configs/hrc/dagger.yaml `stages`) is open longer than its limit.
           Limits come from the expert demonstrations (hrc-ds-1.0 N1 nominal, stage durations measured 03/12).
  still:   (bản 3) the robot stands still in an open stage longer than the expert ever does there.
  wrong:   a state the expert never produces (carrying with an empty closed gripper, holding a part the person did not ask
           for, taking an item that is already packed, letting an item go outside the robot's box).

Stages (start -> end, both observable):
  C4 deliver   palm_up(socket i)                 -> human_cue part_on_palm(socket i)
  C4 clear     human_holds_part                  -> human_cue robot_clear
  I1 prepare   round start (t 0 / previous cup seated) -> human_cue robot_prepared   (not for an 'early' person)
  I1 place_cup coaster_placed(round r)           -> cup seated on that coaster
  I2 serve     pointing complete (onset + 2.2 s) -> robot holds the cake (the expert often takes it before, then no stage)
  I2 place     robot grasps the cake             -> task success
  W3 pick      start / last pack, while a reachable free item exists -> robot holds an unpacked item
  W3 pack      robot holds an item               -> item released inside the robot's box
"""

import numpy as np

from intent_policy.shared.sim_env import GRIP_OPEN, TRAVEL_Z


class StageMonitor:
    def __init__(self, task, env, cfg):
        self.task, self.env, self.ep, self.cfg = task, env, env.ep, cfg
        self.lim = cfg['limits_s']
        self.open = {}  # stage key -> start time
        self.n_ev = 0
        self.empty_carry = 0.0
        self.wrong_hold = 0.0
        self.prev_att = None
        self.anchor, self.anchor_t = None, 0.0
        if task == 'I1':
            vs = (env.info.get('layout') or {}).get('vspec') or {}
            self.early = bool(vs.get('early'))
            self.seated = 0
            if not self.early:
                self.open[('prepare', 0)] = 0.0
        if task == 'I2':
            self.point_full = float(env.info['onset_s']) + 2.2
            self.taken = False
        self._was_packed = {}
        self.cup_touch = 0.0
        self.cup_touch_max = 0.0  # longest continuous touch seen (for measuring the expert)
        if task == 'I1':
            from intent_policy.scenarios.i1 import CUPS

            self.cups = set(CUPS)
        if task == 'W3':
            self.open[('pick',)] = 0.0
        if task == 'C2':
            from intent_policy.experts.c2_resume import marks_left_by_object

            self._c2_left = marks_left_by_object
            self.c2_z0 = {o: float(env.ep.initial[o][2]) for o in ('cup', 'clock')}
            self.c2_done = set()

    # ---------------------------------------------------------------- helpers
    def _new_events(self):
        ev = self.ep.events[self.n_ev :]
        self.n_ev = len(self.ep.events)
        return ev

    def _cue(self, e, name):
        return e['event'] == 'human_cue' and e.get('cue') == name

    def _touches_free_cup(self, att):
        """50/QĐ-HL (04/12/2026): a robot geom is in contact with a cup the robot does not hold."""
        m, d, rs = self.ep.m, self.ep.d, self.ep.validator.robot_set
        for c in d.contact[: d.ncon]:
            for gr, go in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if gr in rs:
                    b = m.body(m.geom_bodyid[go]).name
                    if b in self.cups and b != att:
                        return True
        return False

    # ---------------------------------------------------------------- per tick
    def update(self, action, dt):
        ep, t, task = self.ep, self.ep.t, self.task
        att = ep.attached_name()
        for e in self._new_events():
            if task == 'C4':
                if e['event'] == 'palm_up':
                    self.open[('deliver', e['socket'])] = e['t']
                elif self._cue(e, 'part_on_palm'):
                    self.open.pop(('deliver', e.get('socket')), None)
                elif e['event'] == 'human_holds_part':
                    self.open[('clear',)] = e['t']
                elif self._cue(e, 'robot_clear'):
                    self.open.pop(('clear',), None)
            elif task == 'I1':
                if self._cue(e, 'robot_prepared'):
                    self.open.pop(('prepare', e.get('round')), None)
                elif e['event'] == 'coaster_placed':
                    self.open[('place_cup', e['round'])] = e['t']
            elif task == 'I2':
                if e['event'] == 'robot_grasp' and e.get('object') == 'cake':
                    self.open.pop(('serve',), None)
                    self.taken = True
                    self.open.setdefault(('place',), e['t'])
        if task == 'I1':
            from tools.dagger_collect import progress

            n = progress('I1', ep)
            if n > self.seated:
                for r in range(self.seated, n):
                    self.open.pop(('place_cup', r), None)
                self.seated = n
                if n < 3 and not self.early:
                    self.open.setdefault(('prepare', n), t)
        if task == 'I2':
            if t >= self.point_full and not self.taken:
                self.open.setdefault(('serve',), self.point_full)
            if self.env._success_now():
                self.open.pop(('place',), None)
        # 50/QĐ-HL (04/12/2026): C2 wipe stage per object: opens when the person has lifted it 7 cm (the expert's own cue,
        # c2_expert lifted()), closes when the dust under it is gone. Seed 300001 (R2 10k): the policy held the brush through
        # both lifts (11-20 s, 24-30 s) without wiping; the no-progress rule only fired at 39 s, after the person had finished.
        if task == 'C2':
            left = self._c2_left(ep)
            for o in ('cup', 'clock'):
                if o in self.c2_done:
                    continue
                if left[o] == 0:
                    self.open.pop(('wipe', o), None)
                    self.c2_done.add(o)
                elif ep.pos(o)[2] > self.c2_z0[o] + 0.07:
                    self.open.setdefault(('wipe', o), t)
        wrong = None
        if task == 'W3':
            from intent_policy.scenarios.w3 import box_xy, packed
            from intent_policy.shared.sim_env import robot_reaches

            if att is not None and self.prev_att is None:
                i = int(att[-1])
                if self._was_packed.get(i, False):
                    wrong = f'took_packed_{att}'
                self.open.pop(('pick',), None)
                self.open[('pack',)] = t
            if att is None and self.prev_att is not None:
                i = int(self.prev_att[-1])
                self.open.pop(('pack',), None)
                in_robot_box = np.all(np.abs(ep.pos(self.prev_att)[:2] - box_xy(ep, 'robot')) < [0.07, 0.09])
                if not in_robot_box:
                    wrong = f'released_outside_box_{self.prev_att}'
                self.open[('pick',)] = t
            free = [
                i
                for i in range(6)
                if robot_reaches(ep.pos(f'item{i}')) and not packed(ep, i) and f'item{i}' not in ep.held_by_human
            ]
            if att is None and not free:
                self.open.pop(('pick',), None)
            self._was_packed = {i: bool(packed(ep, i)) for i in range(6)}
        # generic wrong state: an empty closed gripper lifted to travel height (the robot "carries" nothing)
        # 50/QĐ-HL: not for C2, the C2 expert itself moves with a closed empty gripper at travel height (seed 300000, 04/12)
        closed = float(action[-1]) < 0.5 * GRIP_OPEN and task != 'C2'
        if closed and att is None and ep.tcp()[2] > TRAVEL_Z - self.cfg['empty_carry_below_travel_m']:
            self.empty_carry += dt
        else:
            self.empty_carry = 0.0
        if self.empty_carry >= self.cfg['empty_carry_s']:
            wrong = wrong or 'carry_empty_gripper'
        if task == 'C4' and att is not None:
            asked = [k[1] for k in self.open if k[0] == 'deliver']
            if asked and int(att[-1]) not in asked:
                self.wrong_hold += dt
            else:
                self.wrong_hold = 0.0
            if self.wrong_hold >= self.cfg['wrong_part_s']:
                wrong = wrong or f'holds_{att}_asked_{asked}'
        # 50/QĐ-HL (04/12/2026): I1 robot touches a cup it does not hold longer than the expert ever does (dagger.yaml
        # cup_touch_s); in R2, 21/27 failed takeovers started from a cup already knocked over.
        if task == 'I1':
            self.cup_touch = self.cup_touch + dt if self._touches_free_cup(att) else 0.0
            self.cup_touch_max = max(self.cup_touch_max, self.cup_touch)
            if self.cup_touch >= self.cfg.get('cup_touch_s', 1e9):
                wrong = wrong or f'touches_free_cup_{round(self.cup_touch, 2)}s'
        self.prev_att = att
        if wrong:
            return dict(trigger='wrong_state', state=wrong)
        # 49/QĐ-HL bản 3 (04/12/2026): still = the TCP stays inside a still_radius_m ball, while a stage is open, longer than
        # the expert ever stays still in that stage (configs/hrc/dagger.yaml still_s; stages without a value: no still rule)
        tcp = ep.tcp()
        if self.anchor is None or float(np.linalg.norm(tcp - self.anchor)) > self.cfg['still_radius_m']:
            self.anchor, self.anchor_t = tcp, t
        for k, t0 in self.open.items():
            lim = self.cfg.get('still_s', {}).get(f'{task}.{k[0]}')
            if lim is not None and t - max(self.anchor_t, t0) >= lim:
                return dict(
                    trigger='still',
                    stage=k[0],
                    stage_key=[str(x) for x in k],
                    still_s=round(t - max(self.anchor_t, t0), 2),
                    limit_s=lim,
                )
        for k, t0 in self.open.items():
            if t - t0 >= self.lim[f'{task}.{k[0]}']:
                return dict(
                    trigger='overdue',
                    stage=k[0],
                    stage_key=[str(x) for x in k],
                    stage_open_s=round(t - t0, 2),
                    limit_s=self.lim[f'{task}.{k[0]}'],
                )
        return None
