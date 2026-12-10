"""Bounded velocity and cadence corrections from the G1's simulated inertial odometry."""
from collections import deque
import json
import math
from pathlib import Path

import numpy as np


NAMES=("speed_error","longitudinal_offset","lateral_offset","lateral_to_yaw",
       "cadence_bias","cadence_tracking")
LOW=np.array([-.15,-.12,-.12,-.40,-.10,-.35])
HIGH=np.array([.9,.52,1.05,.55,.12,.50])
INITIAL=np.array([.23,.12,.32,.12,-.015,.12])
ZERO=np.zeros(len(NAMES))


def save_weights(path,values):
    record={"format":"g1-stride-tracking-v1","parameters":dict(zip(NAMES,map(float,values))),
            "velocity_window_s":.46,"update_hz":50}
    Path(path).write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")


class StrideTracking:
    def __init__(self,weights):
        if isinstance(weights,(str,Path)):
            d=json.loads(Path(weights).read_text(encoding="utf8"))
            if d["format"]!="g1-stride-tracking-v1":
                raise ValueError("Incompatible stride parameters")
            weights=[d["parameters"][k] for k in NAMES]
        self.gains=np.asarray(weights,dtype=float)
        if self.gains.shape!=LOW.shape or not np.isfinite(self.gains).all() or np.any(
                (self.gains<LOW)|(self.gains>HIGH)):
            raise ValueError("Stride gains are outside their trained bounds")
        self.reset()

    def reset(self):
        self.reference_heading=None
        self.error_world=np.zeros(2)
        self.window=deque(maxlen=23)
        self.velocity_sum=np.zeros(2)

    @staticmethod
    def rotate(xy,angle):
        c,s=math.cos(angle),math.sin(angle)
        return np.array([c*xy[0]-s*xy[1],s*xy[0]+c*xy[1]])

    def control(self,cmd,yaw,velocity,dt):
        cmd=np.asarray(cmd,dtype=float)
        if np.linalg.norm(cmd[:2])<.01 and abs(cmd[2])<.01:
            if self.reference_heading is not None:
                self.reset()
            return cmd,1.
        if self.reference_heading is None:
            self.reference_heading=yaw
        world_v=self.rotate(velocity[:2],yaw)
        if len(self.window)==self.window.maxlen:
            self.velocity_sum-=self.window[0]
        self.window.append(world_v)
        self.velocity_sum+=world_v
        # Integrate the desired path in the commanded heading frame, and actual
        # displacement in the measured frame. No global route or terrain truth is used.
        desired=self.rotate(cmd[:2],self.reference_heading)
        self.reference_heading=math.remainder(self.reference_heading+cmd[2]*dt,2*math.pi)
        self.error_world*=math.exp(-dt*(.10+1.6*abs(cmd[1])+.8*abs(cmd[2])))
        self.error_world+=(desired-world_v)*dt
        np.clip(self.error_world,-.85,.85,out=self.error_world)
        error=self.rotate(self.error_world,-yaw)
        mean_v=self.rotate(self.velocity_sum/len(self.window),-yaw)
        deficit=np.clip(cmd[0]-mean_v[0],-.33,.33)
        # Suppress corrections while manoeuvring around obstacles. Start from
        # an unmodified command while filling the stride-length velocity window.
        steady=(min(1.,len(self.window)/23.)*
                np.clip(1.-abs(cmd[1])/.38,0.,1.)*np.clip(1.-abs(cmd[2])/.62,0.,1.))
        forward=np.clip(cmd[0]/.40,0.,1.)
        speed,along,across,orient,rate,rate_err=self.gains
        out=cmd.copy()
        out[0]+=steady*forward*np.clip(speed*deficit+along*error[0],-.16,.17)
        out[1]+=steady*np.clip(across*error[1],-.16,.16)
        out[2]+=steady*forward*np.clip(orient*error[1],-.13,.13)
        cadence=1.+steady*forward*np.clip(rate+rate_err*deficit,-.12,.16)
        return out,float(cadence)


def wrapped_stride(base,weights):
    class WithStride(base):
        def __init__(self,*args,**kwargs):
            self.stride=StrideTracking(weights)
            super().__init__(*args,**kwargs)
            self.original_phase_step=self.phase_step

        def reset(self,*args,**kwargs):
            super().reset(*args,**kwargs)
            self.stride.reset()
            if hasattr(self,"original_phase_step"):
                self.phase_step=self.original_phase_step

        def step(self,command,joint_offset=None,contact_callback=None):
            cmd,rate=self.stride.control(command,self.yaw(),self.body_velocity(),self.dt)
            self.phase_step=self.original_phase_step*rate
            super().step(cmd,joint_offset,contact_callback)
    return WithStride
