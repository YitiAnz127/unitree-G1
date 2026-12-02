"""Amazon RPL depth student on our existing Unitree 29-DoF MuJoCo model."""
import json
from pathlib import Path

import mujoco
import numpy as np

from unitree_baseline.g1_sim import G1Sim as BodySim, XML_JOINTS, _make_model, _session

POLICY_PATH = Path(__file__).resolve().parent / "rpl_holosoma_model_19999.onnx"
CAMERAS = ('<camera name="rpl_front" pos=".15 .06 .02" euler="0 -.2618 -1.57" fovy="69"/>'
           '<camera name="rpl_back" pos="-.13 -.06 .02" euler="0 .2618 1.57" fovy="69"/>')
GROUPS = np.array([1, 1, 1, 0, 0, 1], dtype=np.uint8)


class G1Sim(BodySim):
    def __init__(self, terrain_xml="", policy_path=None, *, target_delay_ms=0):
        if target_delay_ms not in (0,20):
            raise ValueError("Supported joint-target delays are 0 and 20 ms")
        self.target_delay_ms = target_delay_ms
        self.action_scale = .25
        self.model = _make_model(terrain_xml + CAMERAS)
        self.model.opt.timestep = .002
        self.data = mujoco.MjData(self.model)
        self.torso = self.model.body("torso_link").id
        self.pelvis = self.model.body("pelvis").id
        self.joint_names = tuple(self.model.joint(i).name for i in range(1, self.model.njnt))
        self.session = _session(Path(policy_path or POLICY_PATH).resolve())
        meta = self.session.get_modelmeta().custom_metadata_map
        if tuple(json.loads(meta["dof_names"])) != self.joint_names or self.joint_names != XML_JOINTS:
            raise ValueError("RPL requires the official G1 motor ordering")
        self.kp, self.kd = [np.array(json.loads(meta[k])) for k in ("kp", "kd")]
        self.default_angles = np.array([-.1, 0, 0, .3, -.2, 0] * 2 + [0.] * 17)
        self.last_action = np.zeros(29, np.float32)
        self.last_observation = np.zeros(5761, np.float32)
        self.history = np.zeros((5,115), np.float32)
        self.depth_history = np.zeros((2,2592), np.float32)
        self.histories = (self.history, self.depth_history)
        self.output_name = self.session.get_outputs()[0].name
        self.input_names = [v.name for v in self.session.get_inputs()]
        if self.input_names != ["actor_obs_lower_body","actor_obs_upper_body"]:
            raise ValueError(f"Unsupported RPL input contract {self.input_names}")
        # Upstream reduces 240x135 to 48x27 with OpenCV INTER_CUBIC. The sampling
        # centers are exactly source pixels 2,7,... on both axes (odd factor of 5).
        yy, xx = np.mgrid[0:27, 0:48]
        fy = 13.5 / np.tan(np.deg2rad(69./2))
        rays = np.stack(((xx + .5 - 24) / fy, (13.5 - yy - .5) / fy, -np.ones_like(xx)), -1)
        self.rays = rays.reshape(-1,3)
        self.rays /= np.linalg.norm(self.rays,axis=1,keepdims=True)
        self.ids = np.zeros(1296, np.int32)
        self.dist = np.zeros(1296, np.float64)
        self.cameras = []
        for name in ("rpl_front", "rpl_back"):
            cam = self.model.camera(name)
            rot = np.empty(9)
            mujoco.mju_quat2Mat(rot, cam.quat)
            self.cameras.append((cam.id, cam.pos.copy(), rot.reshape(3,3)))
        self.reset()

    def capture_depth(self):
        d = self.data
        torso_rot = d.xmat[self.torso].reshape(3,3)
        depth = np.empty((2,1296),np.float32)
        for i, (ident, local_pos, local_rot) in enumerate(self.cameras):
            rot = torso_rot @ local_rot
            pos = d.xpos[self.torso] + torso_rot @ local_pos
            d.cam_xpos[ident] = pos
            d.cam_xmat[ident] = rot.ravel()
            # Rays are physical unit vectors. Project their range onto the camera Z axis.
            directions = np.ascontiguousarray(self.rays @ rot.T)
            mujoco.mj_multiRay(self.model,d,pos,directions.ravel(),GROUPS,1,-1,
                               self.ids,self.dist,len(self.rays),4.)
            axial = np.where(self.dist >= 0, self.dist * -self.rays[:,2], 2.)
            depth[i] = (np.clip(axial,.1,2.) - .1) / 1.9 - .5
        return depth.ravel()

    def reset(self, yaw=0., xy=(0.,0.), z_offset=0.):
        super().reset(yaw,xy,z_offset)
        self._tick = 0
        self.previous_target = self.default_angles.copy()
        self._delayed_depth = None
        self.depth_available = True
        # The native run evaluates the policy during init before enabling its
        # actions. Warm the buffers at the known reset pose without advancing time.
        for _ in range(6):
            self._infer(np.zeros(3))

    def _infer(self, cmd):
        d = self.data
        w,x,y,z = d.qpos[3:7]
        gravity = (2*(w*y-x*z), -2*(y*z+w*x), 2*(x*x+y*y)-1)
        walking = float(np.linalg.norm(cmd) > 1e-6)
        frame = np.concatenate((self.last_action, .25*d.qvel[3:6], cmd[2:3], [1.5], cmd[:2],
                                [walking], np.zeros(3), d.qpos[7:]-self.default_angles,
                                .05*d.qvel[6:], gravity, self.default_angles[15:]))
        self.history[:-1] = self.history[1:]
        self.history[-1] = frame
        if self._tick % 5 == 0 and self.depth_available:
            depth = self.capture_depth()
            self.depth_history[0] = self.depth_history[1]
            self.depth_history[1] = depth if self._delayed_depth is None else self._delayed_depth
            self._delayed_depth = depth
        self._tick += 1
        actor = self.history.reshape(1,-1)
        self.last_observation[:575] = actor[0]
        self.last_observation[575:-2] = self.depth_history.ravel()
        self.last_observation[-2:] = cmd[:2]
        action = self.session.run([self.output_name], {self.input_names[0]:self.last_observation[None],
                                                     self.input_names[1]:actor})[0][0]
        self.last_action[:] = np.clip(action, -100.,100.)

    def step(self,command,joint_offset=None,contact_callback=None):
        self._infer(np.asarray(command, dtype=float))
        target = self.default_angles + self.action_scale*self.last_action
        if joint_offset is not None:
            if np.shape(joint_offset) != (29,):
                raise ValueError("joint_offset must have 29 entries")
            target += joint_offset
        applied = self.previous_target if self.target_delay_ms else target
        self.previous_target = target
        for _ in range(10):
            self.data.ctrl[:] = self.kp*(applied - self.data.qpos[7:]) - self.kd*self.data.qvel[6:]
            mujoco.mj_step(self.model,self.data)
            if contact_callback:
                contact_callback(self)
