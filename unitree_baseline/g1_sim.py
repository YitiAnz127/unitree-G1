"""Headless MuJoCo for Unitree's G1 29-DoF velocity/v0 ONNX export."""
from functools import lru_cache
from pathlib import Path
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

ASSETS = Path(__file__).resolve().parent / "assets"
POLICY_PATH = ASSETS / "policy.onnx"
OBS_WIDTHS = (3, 3, 3, 29, 29, 29)
LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
              "wrist_roll", "wrist_pitch", "wrist_yaw")
XML_JOINTS = tuple(
    [f"{side}_{joint}_joint" for side in ("left", "right") for joint in LEG_JOINTS]
    + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    + [f"{side}_{joint}_joint" for side in ("left", "right") for joint in ARM_JOINTS]
)


@lru_cache(maxsize=4)
def _session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def _make_model(terrain_xml):
    xml = ET.parse(ASSETS / "g1_29dof.xml").getroot()
    xml.find("compiler").set("meshdir", str(ASSETS / "meshes"))
    # Put world geometry in its own ray-casting group for simulated range sensors.
    for geom in xml.findall(".//geom"):
        if geom.get("group") == "5":
            raise ValueError("Robot uses terrain ray group 5")
    world = xml.find("worldbody")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 .05",
                  rgba=".25 .29 .33 1", group="5")
    ET.SubElement(world, "light", pos="0 0 4", dir="0 0 -1", directional="true")
    extra = ET.fromstring("<worldbody>" + terrain_xml + "</worldbody>")
    for geom in extra.iter("geom"):
        geom.set("group", "5")
    world.extend(extra)
    return mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


class G1Sim:
    """One step accepts (forward, lateral, yaw rate) and optional XML-order offsets in radians."""
    dt = 0.02

    def __init__(self, terrain_xml="", policy_path=None):
        self.model = _make_model(terrain_xml)
        self.model.opt.timestep = 0.002
        self.data = mujoco.MjData(self.model)
        self.joint_names = tuple(self.model.joint(i).name for i in range(1, self.model.njnt))
        if self.joint_names != XML_JOINTS or not np.array_equal(
                self.model.actuator_trnid[:, 0], np.arange(1, 30)):
            raise ValueError("Unexpected joint/actuator map for the G1 29-DoF policy")
        with (ASSETS / "deploy.yaml").open(encoding="utf-8") as stream:
            cfg = yaml.safe_load(stream)
        self.policy_order = np.asarray(cfg["joint_ids_map"], dtype=int)
        self.xml_order = np.argsort(self.policy_order)
        self.default_angles = np.asarray(cfg["default_joint_pos"])[self.xml_order]
        self.kp = np.asarray(cfg["stiffness"])
        self.kd = np.asarray(cfg["damping"])
        self.action_scale = np.asarray(cfg["actions"]["JointPositionAction"]["scale"])
        self.session = _session(Path(policy_path or POLICY_PATH).resolve())
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.pelvis = self.model.body("pelvis").id
        self.histories = [np.zeros((5, width), dtype=np.float32) for width in OBS_WIDTHS]
        self.obs_scale = [np.asarray(term["scale"], dtype=np.float32)
                          for term in cfg["observations"].values()]
        self.last_action = np.zeros(29, dtype=np.float32)
        self.last_observation = np.zeros(480, dtype=np.float32)
        self.reset()

    def reset(self, yaw=0.0, xy=(0.0, 0.0), z_offset=0.0):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:2] = xy
        self.data.qpos[2] += z_offset
        self.data.qpos[3:7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        self.data.qpos[7:] = self.default_angles
        self.last_action.fill(0)
        self.last_observation.fill(0)
        for history in self.histories:
            history.fill(0)
        mujoco.mj_forward(self.model, self.data)

    def yaw(self):
        w, x, y, z = self.data.qpos[3:7]
        return math.atan2(2 * (w*z + x*y), 1 - 2*(y*y + z*z))

    def body_velocity(self):
        """Return horizontal velocity in heading axes and Euler heading rate."""
        w, x, y, z = self.data.qpos[3:7]
        yaw = self.yaw()
        c, s = math.cos(yaw), math.sin(yaw)
        vx, vy = self.data.qvel[:2]
        # Euler yaw_dot = (sin(roll)*omega_y + cos(roll)*omega_z)/cos(pitch).
        cos_pitch_sq = max(1e-8, 1 - (2 * (w*y - z*x))**2)
        wz = (2*(w*x + y*z)*self.data.qvel[4] + (1 - 2*(x*x + y*y))*self.data.qvel[5]) / cos_pitch_sq
        return np.array([c*vx + s*vy, -s*vx + c*vy, wz])

    def fallen(self):
        q = self.data.qpos
        return bool(not np.isfinite(q).all() or q[2] < 0.42 or
                    1 - 2 * (q[4]**2 + q[5]**2) < math.cos(1.0))

    def step(self, command, joint_offset=None, contact_callback=None):
        """Advance 20 ms. An optional callback can inspect contacts at each physics step."""
        d = self.data
        w, x, y, z = d.qpos[3:7]
        gravity = np.array([2*(w*y - x*z), -2*(y*z + w*x), 2*(x*x + y*y) - 1])
        values = (d.qvel[3:6], gravity, np.asarray(command),
                  (d.qpos[7:] - self.default_angles)[self.policy_order],
                  d.qvel[6:][self.policy_order], self.last_action)
        for history, value, scale in zip(self.histories, values, self.obs_scale):
            history[:-1] = history[1:]
            history[-1] = value * scale
        # Unitree uses term-major, then oldest-to-newest frames within each term.
        self.last_observation = np.concatenate([h.reshape(-1) for h in self.histories])
        self.last_action = self.session.run([self.output_name], {
            self.input_name: self.last_observation[None, :]
        })[0][0]
        target = self.default_angles + (self.last_action * self.action_scale)[self.xml_order]
        if joint_offset is not None:
            joint_offset = np.asarray(joint_offset)
            if joint_offset.shape != (29,):
                raise ValueError("joint_offset must have 29 values in XML joint order")
            target += joint_offset
        for _ in range(10):
            d.ctrl[:] = self.kp * (target - d.qpos[7:]) - self.kd * d.qvel[6:]
            mujoco.mj_step(self.model, d)
            if contact_callback is not None:
                contact_callback(self)
