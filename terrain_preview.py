"""Range-fan feedforward for the G1 gait, learned from physical rollouts.

The same yaw-stabilized fan is used by the navigation stack. Commands, the
body velocity estimate and the oscillator phase are the other runtime inputs.
"""
import json
import math
from pathlib import Path

import numpy as np

from perception import PROBE_DISTANCES, SECTOR_ANGLES, scan_mujoco


NAMES = ("rise_speed", "rise_tracking", "swing_flexion", "bank_speed",
         "bank_lateral", "bank_yaw", "bank_stance_roll")
LOW = np.array([-.9, -.3, -.45, -.45, -1.2, -1.3, -.35])
HIGH = np.array([1.8, 1.1, 1.3, 1.0, 1.7, 1.3, .35])
INITIAL = np.array([.42, .28, .30, .18, .46, .10, .0])
ZERO = np.zeros(len(NAMES))


def geometry(scan):
    """Return forward rise (m) and transverse gradient (m/m) on a clear path."""
    if not np.isfinite(scan).all():
        return 0., 0.
    center = scan[7:12]
    # Large drops, nearby objects and missing support are handled by navigation.
    if np.min(center[:, :2]) < 1.05 or np.max(center[:, 2:]) > 1.19:
        return 0., 0.
    forward = np.median(center[:, 2:], axis=0)
    rise = np.clip(max(forward[0]-forward[1], forward[0]-forward[2])-.016, 0., .20)
    # Each pair is equidistant from the body. Their vertical difference cancels
    # common pelvis-height error. Use near and middle probes to avoid lane edges.
    right = np.array([3, 4, 5])
    left = len(SECTOR_ANGLES)-1-right
    widths = 2*np.abs(np.sin(SECTOR_ANGLES[right,None]))*PROBE_DISTANCES[None,:2]
    slopes = (scan[right,2:4]-scan[left,2:4])/widths
    estimate = float(np.median(slopes))
    disagreement = float(np.median(np.abs(slopes-estimate)))
    confidence = np.clip(1.-disagreement/.035,0.,1.)
    bank = confidence*math.copysign(np.clip(abs(estimate)-.025,0.,.16), estimate)
    return float(rise), float(bank)


class TerrainPreview:
    def __init__(self, weights):
        if isinstance(weights,(Path,str)):
            record=json.loads(Path(weights).read_text(encoding="utf8"))
            if record["format"]!="g1-range-preview-v1":
                raise ValueError("Unsupported range-preview parameters")
            weights=[record["parameters"][n] for n in NAMES]
        self.weights=np.asarray(weights,dtype=float)
        if self.weights.shape!=LOW.shape or not np.isfinite(self.weights).all() or np.any(
                (self.weights<LOW)|(self.weights>HIGH)):
            raise ValueError("Invalid range-preview weights")
        self.reset()

    def reset(self):
        self.tick=0
        self.speed=0.
        self.rise=0.
        self.bank=0.

    def step(self, sim, command):
        cmd=np.asarray(command,dtype=float)
        if not sim.depth_available:
            self.reset()
            return cmd,None
        self.speed += (1.-math.exp(-sim.dt/.26))*(sim.body_velocity()[0]-self.speed)
        if self.tick%4==0:
            pos=sim.data.qpos[:3].copy()
            scan=scan_mujoco(sim.model,sim.data,pos+[0.,0.,.23],sim.yaw(),ground_z=pos[2]-.76)
            rise,bank=geometry(scan)
            # Retain a short memory while the hind edge of the sole crosses a riser.
            self.rise = max(rise, self.rise*math.exp(-4*sim.dt/.30))
            self.bank += .65*(bank-self.bank)
        self.tick+=1
        drive, tracking, flexion, slope_drive, lateral, yaw, stance = self.weights
        direction=float(np.clip(cmd[0]/.40,0.,1.))
        align=float(np.clip(1.-abs(cmd[1])/.35,0.,1.)*np.clip(1.-abs(cmd[2])/.65,0.,1.))
        rise=self.rise*direction*align
        bank=self.bank
        engagement=float(np.clip(np.linalg.norm(cmd[:2])/.3+abs(cmd[2]),0.,1.))
        corrected=cmd.copy()
        speed_error=np.clip(cmd[0]-self.speed,-.28,.28)
        corrected[0]+=np.clip(drive*rise + tracking*min(1.,rise/.07)*speed_error +
                               slope_drive*abs(bank)*direction,-.17,.20)
        corrected[1]+=np.clip(lateral*bank*engagement,-.17,.17)
        corrected[2]+=np.clip(yaw*bank*engagement,-.18,.18)
        offset=np.zeros(29)
        # The left and right oscillators differ by pi. In the upstream G1 gait
        # cos(phase)>0 coincides with the elevated foot. Flex the swing knee;
        # compensate hip and ankle pitch to keep the nominal sole orientation.
        for side,phase in enumerate(sim.phase):
            lift=float(np.clip(flexion*rise, -.055,.14))*max(0.,math.cos(phase))**2
            idx=side*6
            offset[idx] -= .52*lift
            offset[idx+3] += lift
            offset[idx+4] -= .48*lift
            offset[idx+5] += stance*bank
        return corrected,offset


def save_weights(path, weights):
    record={"format":"g1-range-preview-v1","parameters":dict(zip(NAMES,map(float,weights))),
            "fan_rate_hz":12.5,"control_rate_hz":50}
    Path(path).write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")


def wrapped_preview(base, weights):
    class WithPreview(base):
        def __init__(self,*args,**kwargs):
            self.preview=TerrainPreview(weights)
            self.depth_available=True
            super().__init__(*args,**kwargs)
            if not hasattr(self,"phase") or len(self.phase)!=2:
                raise ValueError("Terrain preview requires the two-phase Holosoma gait.")

        def reset(self,*args,**kwargs):
            super().reset(*args,**kwargs)
            self.preview.reset()
            self.depth_available=True

        def step(self,command,joint_offset=None,contact_callback=None):
            corrected,offset=self.preview.step(self,command)
            if offset is not None:
                joint_offset=offset if joint_offset is None else offset+joint_offset
            super().step(corrected,joint_offset,contact_callback)
    return WithPreview
