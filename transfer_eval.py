"""Holosoma walking transfer probe at 50 Hz policy / 500 Hz physics.

Uses a subset of NJU's G2 mechanical perturbations on this project's navigation
tasks. The motion-tracking reference clips, 1 kHz G2 loop and hardware bridge
are outside this walking probe.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from evaluate import DEFAULT_GAIT, DEFAULT_VISION, run_case
from holosoma_baseline.g1_sim import G1Sim, POLICY_PATH


SOURCE = ("https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/"
          "blob/f8f60d7bbdba68468c050ef100af02d752ca238e/docs/SIM2SIM.md")
SEEDS = (681301,681449)
CASES = ("curb","depth_loss")


@dataclass(frozen=True)
class Setting:
    delay_ms: int = 0
    torso_extra_kg: float = 0.
    kp_scale: float = 1.
    friction: float | None = None


PROFILES = {
    "reference": Setting(),                       # Actual scene friction.
    "mu1": Setting(friction=1.),
    "delay": Setting(delay_ms=20, friction=1.),   # Paired latency comparison with mu1.
    "loaded_soft": Setting(20,1.8,.85,.6),
    "loaded_stiff": Setting(20,1.8,1.15,1.),
}


class PhysicsMetrics:
    def __init__(self, sim):
        model = sim.model
        if not np.all(model.actuator_ctrllimited) or not np.allclose(model.actuator_gear[:,0], 1.):
            raise ValueError("Expected effort-limited G1 torque motors with unit gear")
        limits = model.actuator_ctrlrange
        if not np.allclose(-limits[:,0],limits[:,1]) or not np.all(limits[:,1] > 0):
            raise ValueError("Expected symmetric nonzero G1 effort limits")
        self.limits = limits[:,1].copy()
        self.joint_names = sim.joint_names
        self.req_max = np.zeros(model.nu)
        self.applied_max = np.zeros(model.nu)
        self.ticks = self.req_above_90 = self.applied_above_90 = 0
        self.max_tilt = self.first_frame_torque = 0.
        self.min_z = float("inf")
        self.fall_time = None

    def sample(self, sim):
        data = sim.data
        # ctrl contains pre-clipping PD requests; actuator_force is measured after control clipping.
        req = np.abs(data.ctrl) / self.limits
        applied = np.abs(data.actuator_force) / self.limits
        self.req_max = np.maximum(self.req_max,req)
        self.applied_max = np.maximum(self.applied_max,applied)
        self.req_above_90 += int(req.max() > .9)
        self.applied_above_90 += int(applied.max() > .9)
        if self.ticks < 10:
            self.first_frame_torque = max(self.first_frame_torque,float(np.abs(data.ctrl).max()))
        self.ticks += 1
        q = data.qpos
        tilt = math.degrees(math.acos(float(np.clip(1-2*(q[4]**2+q[5]**2),-1,1))))
        self.max_tilt = max(self.max_tilt,tilt)
        self.min_z = min(self.min_z,float(q[2]))
        if self.fall_time is None and (q[2] < .5 or tilt > 60):
            self.fall_time = float(data.time)

    def result(self):
        if self.ticks == 0:
            raise RuntimeError("Missing physics samples")
        req_ok = 1. - self.req_above_90 / self.ticks
        return {
            "physics_steps": self.ticks, "max_pelvis_tilt_deg": self.max_tilt,
            "min_pelvis_world_height_m": self.min_z, "first_absolute_fall_criterion_s": self.fall_time,
            "max_requested_torque_ratio": float(self.req_max.max()),
            "max_applied_torque_ratio": float(self.applied_max.max()),
            "worst_requested_joint": self.joint_names[int(self.req_max.argmax())],
            "fraction_substeps_all_requested_at_most_0p9": req_ok,
            "fraction_substeps_all_applied_at_most_0p9": 1.-self.applied_above_90/self.ticks,
            "requested_torque_margin_99pct": req_ok >= .99,
            "first_policy_period_peak_requested_nm": self.first_frame_torque,
        }


class TransferPhysics:
    def __init__(self, setting, **kwargs):
        super().__init__(**kwargs, target_delay_ms=setting.delay_ms)
        m = self.model
        if setting.torso_extra_kg:
            torso = m.body("torso_link").id
            mass = float(m.body_mass[torso])
            m.body_mass[torso] += setting.torso_extra_kg
            m.body_inertia[torso] *= (mass + setting.torso_extra_kg)/mass
            mujoco.mj_setConst(m,self.data)
        if setting.friction is not None:
            # MuJoCo contact mixing otherwise masks a low-friction override.
            m.geom_friction[:,0] = setting.friction
        if setting.kp_scale != 1.:
            self.kp *= setting.kp_scale
        self.metrics = PhysicsMetrics(self)

    def step(self, command, joint_offset=None, contact_callback=None):
        def observe(sim):
            if contact_callback:
                contact_callback(sim)
            self.metrics.sample(sim)
        super().step(command,joint_offset,observe)

class TransferSim(TransferPhysics, G1Sim):
    """Original Holosoma transfer environment, also used by braking training."""


def run(job):
    profile, case, seed, vision, *policies = job
    setting = PROFILES[profile]
    sim = None
    policy = policies[0] if policies else POLICY_PATH
    if policies:
        from policy_runtime import simulator_type
        class SelectedTransfer(TransferPhysics, simulator_type(policy)):
            pass
        cls = SelectedTransfer
    else:
        cls = TransferSim

    def construct(**kwargs):
        nonlocal sim
        sim = cls(setting,**kwargs)
        return sim

    row = run_case(case,seed,policy,vision,sim_factory=construct)
    row.pop("trace")
    physics = sim.metrics.result()
    return {"profile":profile, "setting":asdict(setting), "case":case, "seed":seed,
            "task_passed":row["passed"], "fallen":row["fallen"] or physics["first_absolute_fall_criterion_s"] is not None,
            "navigation":row, "physics":physics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--vision",type=Path,help="Override the controller recipe's perception weights")
    parser.add_argument("--gait",type=Path,default=DEFAULT_GAIT)
    parser.add_argument("--profiles",nargs="+",choices=PROFILES,default=tuple(PROFILES))
    parser.add_argument("--cases",nargs="+",choices=CASES,default=CASES)
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    jobs = [(p,c,s,args.vision,args.gait) for p in args.profiles for c in args.cases for s in args.seeds]
    with ProcessPoolExecutor(max_workers=min(args.workers,len(jobs))) as pool:
        rows = list(pool.map(run,jobs))
    report = {"protocol":"g1_walking_transfer_v1", "reference":SOURCE, "policy":str(args.gait),
              "vision":str(args.vision), "physics_hz":500, "policy_hz":50, "rows":rows}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    for profile in args.profiles:
        group = [r for r in rows if r["profile"]==profile]
        print(profile, "tasks", sum(r["task_passed"] for r in group), "/", len(group),
              "falls", sum(r["fallen"] for r in group),
              "torque_margin", sum(r["physics"]["requested_torque_margin_99pct"] for r in group))


if __name__ == "__main__":
    main()
