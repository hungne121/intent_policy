"""MuJoCo UR3e + SusGrip simulator: joint-target control, IK, grasp contacts, rendering.

The environment knows only the robot. Scene objects, humans and task logic are added by
`env.scene_builder` and `scenarios/`; this module never contains scenario behaviour.
"""

import json
import time
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from intent_policy.sim.robot_interface import RobotState
from intent_policy.sim.viewer_lifecycle import ViewerClosed, close_viewer, launch_viewer

ROOT = Path(__file__).resolve().parents[2]
ARM = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
GRIPPER_OPEN = 0.085


class ManipulationEnv:
    """20 Hz joint-target interface; physics runs at 500 Hz.

    `model_xml` (string) takes precedence over `model_path`; both default to the base scene.
    """

    def __init__(
        self,
        config: str | Path = ROOT / 'configs/robot.yaml',
        gui: bool = False,
        model_path: str | Path | None = None,
        model_xml: str | None = None,
    ):
        self.cfg = yaml.safe_load(Path(config).read_text())
        if model_xml is not None:
            self.model = mujoco.MjModel.from_xml_string(model_xml)
        else:
            model_path = Path(model_path or self.cfg['model'])
            self.model = mujoco.MjModel.from_xml_path(
                str(model_path if model_path.is_absolute() else ROOT / model_path)
            )
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self.arm_ids = np.array([self.model.joint(n).id for n in ARM])
        self.qids = self.model.jnt_qposadr[self.arm_ids]
        self.dids = self.model.jnt_dofadr[self.arm_ids]
        self.gid = self.model.joint('gripper_joint').qposadr[0]
        self.tcp = self.model.site('tcp').id
        # Only joints flagged `limited` have a meaningful range (UR3e wrist_3 is unlimited and
        # its range is [0, 0] in the asset: clipping to it would lock the gripper yaw).
        rng = self.model.jnt_range[self.arm_ids].copy()
        unlimited = self.model.jnt_limited[self.arm_ids] == 0
        rng[unlimited] = [-np.inf, np.inf]
        self.arm_limits = rng
        self.dt = 1.0 / self.cfg['control_hz']
        self.substeps = round(self.dt / self.model.opt.timestep)
        if not np.isclose(self.substeps * self.model.opt.timestep, self.dt):
            raise ValueError('control_hz must divide the physics rate')
        self.mimics = json.loads((ROOT / 'assets/provenance.json').read_text())['mimics']
        self.finger_bodies = {
            side: {
                i
                for i in range(self.model.nbody)
                if f'_{side[0]}_' in self.model.body(i).name
                and ('pad' in self.model.body(i).name or 'finger' in self.model.body(i).name)
            }
            for side in ('left', 'right')
        }
        ag = self.cfg.get('assisted_grasp', {})
        self.assisted = bool(ag.get('enabled', False))
        self.close_below = float(ag.get('close_below', 0.03))
        self.open_above = float(ag.get('open_above', 0.05))
        # gripper-joint travel the fingers are still commanded past the contact width while attached (2 mm: legacy);
        # scenes may set less (scene.grasp_hold_squeeze_m): the fingers' linkage multiplies it at the fingertips
        self.hold_squeeze = float(ag.get('hold_squeeze_m', 0.002))
        # attach at the physics substep of the two-finger contact (scene.grasp_attach_substep): checked only after the
        # 50 ms tick, the closing fingers kept pressing at the 40 N force limit and sank 3-4 mm into a can (2026-10-30)
        self.attach_substep = False
        self.last_ik_error = 0.0  # position residual of the last solve_ik [m]
        self.grasp_welds: dict[int, int] = {}  # body id -> weld equality id (set by scenario)
        self.attached: int | None = None  # body currently attached by assisted grasp
        self.attach_opening = 0.0  # finger gap when the attachment was made
        self.viewer = None
        self.viewer_thread = None
        self.renderers: dict[tuple[int, int], mujoco.Renderer] = {}  # one per image size (policy cameras, videos)
        self.render_option = None
        # Read-only collection audits, called at physics rate. Never modify commands.
        self.physics_observers = []
        self.pre_physics_observers = []
        # Independent force controllers (e.g. a physical human), run before each
        # integration step. They do not replace the robot's action interface.
        self.physics_controllers = []
        # Solver-aligned contact forces, before post-integration geometry refresh.
        self.solver_observers = []
        self.reset()
        if gui:
            self.viewer, self.viewer_thread = launch_viewer(self.model, self.data)

    def reset(self, home: np.ndarray | None = None) -> RobotState:
        """Reset physics, put the arm at `home` (default config home) with the gripper open.

        Scene objects keep their XML default pose; scenarios place them after this call.
        """
        mujoco.mj_resetData(self.model, self.data)
        self.attached = None
        self._guarded = False  # guarded close entered (setpoint pulled back once)
        home = np.asarray(self.cfg['home'] if home is None else home, dtype=float)
        self.data.qpos[self.qids] = home
        self.set_gripper_qpos(GRIPPER_OPEN)
        self.data.ctrl[:] = np.r_[home, GRIPPER_OPEN]
        mujoco.mj_forward(self.model, self.data)
        return self.observe()

    def set_gripper_qpos(self, opening: float) -> None:
        self.data.qpos[self.gid] = opening
        for name, _, offset, mult in self.mimics:
            self.data.qpos[self.model.joint(name).qposadr[0]] = offset + mult * opening

    def settle(self, ticks: int) -> None:
        """Advance physics while holding the current command, then zero the clock."""
        for _ in range(ticks * self.substeps):
            for controller in self.physics_controllers:
                controller(self.model, self.data)
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0

    def finger_contacts(self, body_id: int) -> set[str]:
        """Return finger sides ('left'/'right') touching `body_id` with positive normal force."""
        sides = set()
        force = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            if body_id not in (b1, b2):
                continue
            other = b2 if b1 == body_id else b1
            mujoco.mj_contactForce(self.model, self.data, i, force)
            if force[0] <= 0.01:
                continue
            for side, bodies in self.finger_bodies.items():
                if other in bodies:
                    sides.add(side)
        return sides

    def _finger_touching(self) -> bool:
        """61/QĐ-DL guarded close: a finger is within `contact_close_gap` of a graspable body (or touches it)."""
        gap = float(self.cfg.get('contact_close_gap', 0.0))
        if not hasattr(self, '_finger_geoms'):
            fb = set().union(*self.finger_bodies.values())
            col = lambda g: self.model.geom_contype[g] or self.model.geom_conaffinity[g]
            self._finger_geoms = [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in fb and col(g)]
            self._grasp_geoms = [
                g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in self.grasp_welds and col(g)
            ]
        if gap <= 0:
            return any(self.finger_contacts(b) for b in self.grasp_welds)
        for a in self._finger_geoms:
            for b in self._grasp_geoms:
                if mujoco.mj_geomDistance(self.model, self.data, a, b, gap, None) < gap:
                    return True
        return False

    def register_graspable(self, body_id: int, weld_id: int) -> None:
        """Declare a graspable body and its (inactive) gripper weld for assisted grasping."""
        self.grasp_welds[body_id] = weld_id

    def is_grasped(self, body_id: int) -> bool:
        """Assisted mode: body attached to the gripper; otherwise both fingers push on it."""
        if self.assisted and body_id in self.grasp_welds:
            return self.attached == body_id
        return self.finger_contacts(body_id) == {'left', 'right'}

    def _attach(self, body_id: int) -> None:
        """Activate the gripper weld keeping the current relative pose (no jump)."""
        m, d = self.model, self.data
        eid = self.grasp_welds[body_id]
        g = m.eq_obj1id[eid]
        rot_g = d.xmat[g].reshape(3, 3)
        m.eq_data[eid, 0:3] = 0
        m.eq_data[eid, 3:6] = rot_g.T @ (d.xpos[body_id] - d.xpos[g])
        q = np.zeros(4)
        mujoco.mju_negQuat(q, d.xquat[g])
        rel = np.zeros(4)
        mujoco.mju_mulQuat(rel, q, d.xquat[body_id])
        m.eq_data[eid, 6:10] = rel
        d.eq_active[eid] = True
        self.attached = body_id
        self.attach_opening = float(d.qpos[self.gid])

    def _release(self) -> None:
        if self.attached is not None:
            self.data.eq_active[self.grasp_welds[self.attached]] = False
            self.attached = None

    def _update_assisted_grasp(self, command: float) -> None:
        if not self.assisted:
            return
        if command > self.open_above:
            self._release()
        elif command < self.close_below and self.attached is None:
            for body_id in self.grasp_welds:
                if self.finger_contacts(body_id) == {'left', 'right'}:
                    self._attach(body_id)
                    break

    def observe(self) -> RobotState:
        """Robot proprioception; quaternions at this boundary are XYZW."""
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.data.site_xmat[self.tcp])
        return RobotState(
            self.data.qpos[self.qids].copy(),
            self.data.qvel[self.dids].copy(),
            self.data.site_xpos[self.tcp].copy(),
            q[[1, 2, 3, 0]],
            float(self.data.qpos[self.gid]),
            float(self.data.time),
        )

    def hold(self) -> np.ndarray:
        """Stop queued arm motion while preserving current gripper target [7]."""
        return np.r_[self.data.qpos[self.qids], self.data.ctrl[6]]

    def step(self, action: np.ndarray) -> RobotState:
        """Apply finite [7] target with joint/velocity bounds for one control tick."""
        if self.viewer is not None and not self.viewer.is_running():
            raise ViewerClosed()
        started_at = time.monotonic()
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError('Action must be finite shape (7,)')
        limits = self.arm_limits
        arm = np.clip(action[:6], limits[:, 0], limits[:, 1])
        vmax = np.asarray(self.cfg['max_joint_speed'], float) * self.dt  # scalar or per joint [rad/s]
        arm = self.data.qpos[self.qids] + np.clip(arm - self.data.qpos[self.qids], -vmax, vmax)
        if self.assisted and action[6] > self.open_above:
            self._release()  # opening command frees the object immediately
        grip = np.clip(action[6], 0, GRIPPER_OPEN)
        if self.attached is not None:
            # Hold the fingers at the contact width: the weld carries the load, the fingers do not
            # keep squeezing (squeezing a small handle twists the object about the vertical axis).
            grip = max(grip, self.attach_opening - self.hold_squeeze)
        v_close = self.cfg['max_gripper_speed']
        slow = float(self.cfg.get('contact_close_speed', v_close))
        base_ctrl = float(self.data.ctrl[6])
        guard = self.assisted and self.attached is None and grip < base_ctrl and self._finger_touching()
        if guard:
            # 61/QĐ-DL guarded close: close at the slow speed only. On ENTRY (62/QĐ-DL: once, not every tick) the
            # servo setpoint is pulled back to the measured opening: it ran ahead of the fingers by several mm = a
            # squeeze of kp x lead. Pulling it back every tick kept the servo behind and the opening fell at ~9 mm/s,
            # below the gripper's slowest speed (measured 17/11, I3 seed 0: 1.05 s per grasp).
            v_close = slow
            if not self._guarded:
                base_ctrl = max(base_ctrl, float(self.data.qpos[self.gid]) - slow * self.dt)
                self.data.ctrl[6] = base_ctrl
        self._guarded = guard
        grip = base_ctrl + np.clip(grip - base_ctrl, -v_close * self.dt, self.cfg['max_gripper_speed'] * self.dt)
        # Linearly ramp the position targets across the physics substeps (first-order hold)
        # instead of a step input: avoids an acceleration spike every control tick.
        previous, target = self.data.ctrl.copy(), np.r_[arm, grip]
        if self.pre_physics_observers:
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_collision(self.model, self.data)
            for observer in self.pre_physics_observers:
                observer(self.model, self.data)
        closing = self.assisted and self.attach_substep and action[6] < self.close_below and self.attached is None
        for i in range(self.substeps):
            self.data.ctrl[:] = previous + (target - previous) * (i + 1) / self.substeps
            for controller in self.physics_controllers:
                controller(self.model, self.data)
            mujoco.mj_step(self.model, self.data)
            for observer in self.solver_observers:
                observer(self.model, self.data)
            if closing and v_close > slow and self._finger_touching():
                # first touch inside this tick: from here on close at the guarded speed only
                rest = (self.substeps - i - 1) / self.substeps * self.dt
                now = max(float(self.data.ctrl[6]), float(self.data.qpos[self.gid]))
                previous[6] = now
                target[6] = now - slow * rest
                v_close = slow
                self._guarded = True
            if closing:
                for body_id in self.grasp_welds:
                    if self.finger_contacts(body_id) == {'left', 'right'}:
                        self._attach(body_id)
                        closing = False
                        hold = max(float(self.data.ctrl[6]), self.attach_opening - self.hold_squeeze)
                        previous[6] = target[6] = hold  # stop closing: the fingers stay at the contact width
                        break
            if self.physics_observers:
                mujoco.mj_kinematics(self.model, self.data)
                # mj_step contacts precede integration; audit current geometry against
                # current contacts, never use the previous pose to dismiss penetration.
                mujoco.mj_collision(self.model, self.data)
            for observer in self.physics_observers:
                observer(self.model, self.data)
        self._update_assisted_grasp(float(action[6]))
        if self.viewer:
            self.viewer.sync()
            time.sleep(max(0.0, self.dt - (time.monotonic() - started_at)))
        return self.observe()

    def solve_ik(
        self, position: np.ndarray, quaternion: np.ndarray | None = None, seed: np.ndarray | None = None, data=None
    ) -> np.ndarray:
        """Damped least-squares IK returns arm [6]; never changes live physics state.

        Default orientation is the top-down grasp pose rotated by `tool_yaw_deg` (robot config) about world Z
        (-90: fingers close along world Y, 0: along world X). `seed` / `data` (57/QĐ-DL, prediction only): start
        from these arm joints and solve in a scratch MjData; `last_ik_error` is then left untouched.
        """
        d = self.ik_data if data is None else data
        d.qpos[:] = self.data.qpos
        if seed is not None:
            d.qpos[self.qids] = seed
        target_rot = (
            Rotation.from_euler('xyz', [np.pi, 0, np.radians(self.cfg.get('tool_yaw_deg', -90.0))]).as_matrix()
            if quaternion is None
            else Rotation.from_quat(quaternion).as_matrix()
        )
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        limits = self.arm_limits
        for _ in range(100):
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            ep = np.asarray(position) - d.site_xpos[self.tcp]
            er = Rotation.from_matrix(target_rot @ d.site_xmat[self.tcp].reshape(3, 3).T).as_rotvec()
            error = np.r_[ep, er * 0.3]
            if np.linalg.norm(error) < 0.0003:
                break
            mujoco.mj_jacSite(self.model, d, jp, jr, self.tcp)
            jac = np.vstack([jp[:, self.dids], jr[:, self.dids] * 0.3])
            delta = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * 1e-4, error)
            d.qpos[self.qids] += np.clip(delta, -0.12, 0.12)
            d.qpos[self.qids] = np.clip(d.qpos[self.qids], limits[:, 0], limits[:, 1])
        mujoco.mj_kinematics(self.model, d)
        if data is None:
            self.last_ik_error = float(np.linalg.norm(np.asarray(position) - d.site_xpos[self.tcp]))
        return d.qpos[self.qids].copy()

    def render(self, camera: str = 'high', width: int = 640, height: int = 480) -> np.ndarray:
        """Render uint8 RGB [height,width,3]; one renderer per image size, allocated on first request (re-creating
        one per call when sizes alternate, e.g. the policy cameras and a video frame, costs ~0.2 s each)."""
        renderer = self.renderers.get((width, height))
        if renderer is None:
            self.model.vis.global_.offwidth = max(width, self.model.vis.global_.offwidth)
            self.model.vis.global_.offheight = max(height, self.model.vis.global_.offheight)
            renderer = self.renderers[(width, height)] = mujoco.Renderer(self.model, height=height, width=width)
            if self.render_option is None:
                self.render_option = mujoco.MjvOption()
                self.render_option.sitegroup[:] = 0  # camera images: no debug sites (e.g. the red TCP marker)
        if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SKIN, 'human_surface') >= 0:
            self.render_option.geomgroup[5] = 0  # hide rigid visuals only; audit alpha/contact masks stay intact
        renderer.update_scene(self.data, camera=camera, scene_option=self.render_option)
        return renderer.render().copy()

    def close(self) -> None:
        """Release viewer and offscreen GL resources."""
        if self.viewer:
            close_viewer(self.viewer, self.viewer_thread)
            self.viewer = None
            self.viewer_thread = None
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
