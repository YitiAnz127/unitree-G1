"""Holosoma G1 FastSAC on the same official Unitree MuJoCo robot used for evaluation.

Source: amazon-far/holosoma@69920d1e6715e7965f92098c0e5b9dfabbf18135,
holosoma_cpp/src/{observation,locomotion_policy,policy}.cpp and the G1 loco preset.
"""
import json
from pathlib import Path

import mujoco
import numpy as np
import yaml

from unitree_baseline.g1_sim import G1Sim as UnitreeSim, XML_JOINTS, _make_model, _session

HERE = Path(__file__).resolve().parent
POLICY_PATH = HERE / "fastsac_g1_29dof.onnx"


class G1Sim(UnitreeSim):
    def __init__(self, terrain_xml="", policy_path=None, *, target_delay_ms=0):
        if target_delay_ms not in (0,20):
            raise ValueError("Supported joint target delays are 0 and 20 ms")
        self.target_delay_ms = target_delay_ms
        self.model = _make_model(terrain_xml)
        self.model.opt.timestep = .002
        self.data = mujoco.MjData(self.model)
        self.pelvis = self.model.body("pelvis").id
        self.joint_names = tuple(self.model.joint(i).name for i in range(1, self.model.njnt))
        self.session = _session(Path(policy_path or POLICY_PATH).resolve())
        meta = self.session.get_modelmeta().custom_metadata_map
        with (HERE / "g1-29dof-loco.yaml").open(encoding="utf-8") as stream:
            cfg = yaml.safe_load(stream)
        self.kp, self.kd = [np.asarray(json.loads(meta[k])) for k in ("kp", "kd")]
        if (self.joint_names != XML_JOINTS or tuple(json.loads(meta["dof_names"])) != XML_JOINTS
                or not np.array_equal(self.model.actuator_trnid[:, 0], np.arange(1, 30))):
            raise ValueError("Holosoma actuator/metadata order differs from the G1 29-DoF model")
        self.default_angles = np.asarray(cfg["robot"]["default_dof_angles"])
        self.action_scale = cfg["task"]["policy_action_scale"]
        self.phase_step = 2 * np.pi * self.dt / cfg["task"]["gait_period"]
        self.obs_terms = sorted(cfg["observation"]["obs_dict"]["actor_obs"])
        self.obs_scales = cfg["observation"]["obs_scales"]
        self.input_name, self.output_name = self.session.get_inputs()[0].name, self.session.get_outputs()[0].name
        self.last_observation = np.zeros(100, dtype=np.float32)
        self.last_action = np.zeros(29, dtype=np.float32)
        self.histories = ()
        self.reset()

    def reset(self, yaw=0., xy=(0., 0.), z_offset=0.):
        super().reset(yaw, xy, z_offset)
        self.phase = np.array([0., np.pi])
        self.standing = True
        if self.target_delay_ms:
            self.queued_target = self.default_angles.copy()

    def step(self, command, joint_offset=None, contact_callback=None):
        cmd = np.asarray(command, dtype=float)
        if np.linalg.norm(cmd[:2]) < .01 and abs(cmd[2]) < .01:
            self.phase[:] = np.pi
            self.standing = True
        elif self.standing:
            self.phase[:] = (0., np.pi)
            self.standing = False
        else:
            self.phase[:] = (self.phase + self.phase_step + np.pi) % (2*np.pi) - np.pi
        d = self.data
        w, x, y, z = d.qpos[3:7]
        terms = {
            "actions": self.last_action, "base_ang_vel": d.qvel[3:6],
            "command_ang_vel": cmd[2:], "command_lin_vel": cmd[:2], "cos_phase": np.cos(self.phase),
            "dof_pos": d.qpos[7:] - self.default_angles, "dof_vel": d.qvel[6:],
            "projected_gravity": np.array([2*(w*y-x*z), -2*(y*z+w*x), 2*(x*x+y*y)-1]),
            "sin_phase": np.sin(self.phase),
        }
        self.last_observation[:] = np.concatenate([terms[k] * self.obs_scales[k] for k in self.obs_terms])
        action = self.session.run([self.output_name], {self.input_name: self.last_observation[None]})[0][0]
        self.last_action[:] = np.clip(action, -100., 100.)
        target = self.default_angles + self.last_action * self.action_scale
        if joint_offset is not None:
            joint_offset = np.asarray(joint_offset)
            if joint_offset.shape != (29,):
                raise ValueError("joint_offset must have 29 values in XML joint order")
            target += joint_offset
        if self.target_delay_ms:
            target, self.queued_target = self.queued_target, target
        for _ in range(10):
            d.ctrl[:] = self.kp * (target - d.qpos[7:]) - self.kd * d.qvel[6:]
            mujoco.mj_step(self.model, d)
            if contact_callback is not None:
                contact_callback(self)
