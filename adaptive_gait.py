"""Portable closed-loop command residual for the Holosoma G1 locomotion actor.

Inputs are a body-frame velocity request, IMU attitude and body-frame odometry.
The simulation adapter supplies noise-free MuJoCo odometry. A robot would need
an onboard state estimator with the same frame, sign, units and update rate.
"""
import math
from pathlib import Path

import numpy as np


NAMES = ("forward_feedforward", "forward_p", "forward_i", "lateral_p",
         "lateral_i", "heading_p", "yaw_rate_p", "roll_to_lateral")
INITIAL = np.array([1.14,.26,.20,1.25,1.10,2.25,.28,.55])
LOW = np.array([.92,0.,0.,0.,0.,0.,0.,-.50])
HIGH = np.array([1.52,1.65,1.25,1.95,1.75,3.1,1.0,1.1])
IDENTITY = np.array([1.,0.,0.,0.,0.,0.,0.,0.])
VERSION = 1
GATE_NAMES = ("floor","ceiling","roll_gain","velocity_error_gain","command_slew_attenuation")


class AdaptiveGait:
    def __init__(self, gains, gate=None):
        self.gains = np.asarray(gains,dtype=float)
        if self.gains.shape != (len(NAMES),) or not np.all(np.isfinite(self.gains)):
            raise ValueError("Invalid adaptive gait gains")
        if np.any(self.gains < LOW) or np.any(self.gains > HIGH):
            raise ValueError("Adaptive gait gains outside the supported controller domain")
        self.gate = None if gate is None else np.asarray(gate,dtype=float).copy()
        if self.gate is not None:
            if (self.gate.shape != (len(GATE_NAMES),) or not np.isfinite(self.gate).all()
                or not 0 <= self.gate[0] <= self.gate[1] <= 1 or np.any(self.gate[2:] < 0)):
                raise ValueError("Invalid motion feedback gate")
        self.reset()

    @classmethod
    def from_file(cls, path):
        with np.load(path,allow_pickle=False) as data:
            version = int(data["version"])
            if version not in (VERSION,2) or tuple(data["names"]) != NAMES:
                raise ValueError("Incompatible adaptive gait weights")
            if version == 2:
                if tuple(data["gate_names"]) != GATE_NAMES:
                    raise ValueError("Incompatible feedback gate features")
                return cls(data["gains"],data["gate"])
            return cls(data["gains"])

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("wb") as stream:
            fields = {} if self.gate is None else dict(gate_names=np.array(GATE_NAMES),gate=self.gate)
            np.savez(stream,version=VERSION if self.gate is None else 2,names=np.array(NAMES),
                     gains=self.gains,**fields)

    def reset(self):
        self.heading_reference = None
        self.integral_world = np.zeros(2)
        self.filtered = np.zeros(3)
        self.filtered_roll = 0.
        if self.gate is not None:
            self.command_average = np.zeros(3)
            self.gate_weight = float(self.gate[0])

    def command(self, nominal, heading, body_velocity, dt, roll=0.):
        nominal = np.asarray(nominal,dtype=float)
        velocity = np.asarray(body_velocity,dtype=float)
        if nominal.shape != (3,) or velocity.shape != (3,) or not 0 < dt <= .1:
            raise ValueError("Expected three velocities and an update interval in (0, 0.1] s")
        if not np.isfinite([*nominal,*velocity,heading,roll]).all():
            raise ValueError("Expected finite command, IMU and odometry measurements")
        if np.linalg.norm(nominal[:2]) < .01 and abs(nominal[2]) < .01:
            if self.heading_reference is not None:
                self.reset()
            return nominal.copy()
        if self.heading_reference is None:
            self.heading_reference = heading
            self.filtered[:] = velocity
            self.filtered_roll = roll
        alpha = 1 - math.exp(-dt/.24)
        self.filtered += alpha*(velocity-self.filtered)
        self.filtered_roll += alpha*(roll-self.filtered_roll)
        heading_error = math.remainder(self.heading_reference-heading,2*math.pi)
        self.heading_reference = math.remainder(self.heading_reference+nominal[2]*dt,2*math.pi)

        c,s = math.cos(heading),math.sin(heading)
        body_to_world = np.array(((c,-s),(s,c)))
        error = nominal[:2] - self.filtered[:2]
        # The bounded integral stays in an inertial frame while the body turns.
        self.integral_world += (body_to_world @ error)*dt
        np.clip(self.integral_world,-.62,.62,out=self.integral_world)
        integ = body_to_world.T @ self.integral_world
        ff, px, ix, py, iy, ph, pw, kr = self.gains
        forward = ff*nominal[0] + px*error[0] + ix*integ[0]
        lateral = nominal[1] + py*error[1] + iy*integ[1] + kr*self.filtered_roll
        yaw_rate = nominal[2] + ph*heading_error + pw*(nominal[2]-self.filtered[2])
        corrected = np.clip((forward,lateral,yaw_rate),(-.70,-.48,-.75),(1.05,.48,.75))
        if self.gate is None:
            return corrected
        floor,ceiling,roll_gain,error_gain,slew_gain = self.gate
        if floor == ceiling:
            if floor == 1:
                return corrected
            if not floor:
                return nominal.copy()
            return nominal + floor*(corrected-nominal)
        # The filtered command provides a continuous measure of recent manoeuvres.
        # Tracking error and body roll remain available during blind locomotion.
        slew = np.linalg.norm((nominal-self.command_average)*[1.,1.,.45])
        self.command_average += (1-math.exp(-dt/.35))*(nominal-self.command_average)
        excitation = min(1., roll_gain*abs(self.filtered_roll) + error_gain*np.linalg.norm(error))
        target_weight = floor+(ceiling-floor)*excitation/(1+slew_gain*slew)
        self.gate_weight += (1-math.exp(-dt/.22))*(target_weight-self.gate_weight)
        return nominal + self.gate_weight*(corrected-nominal)


def wrapped_simulator(base_class, weights):
    """Return a compatible simulator class; weights is a file or candidate gain vector."""
    template = (AdaptiveGait.from_file(weights) if isinstance(weights,(str,Path))
                else AdaptiveGait(weights))

    class WithAdaptiveGait(base_class):
        def __init__(self,*args,**kwargs):
            self.adaptive = AdaptiveGait(template.gains,template.gate)
            super().__init__(*args,**kwargs)

        def reset(self,*args,**kwargs):
            super().reset(*args,**kwargs)
            self.adaptive.reset()

        def step(self,command,joint_offset=None,contact_callback=None):
            w,x,y,z = self.data.qpos[3:7]
            roll = math.atan2(2*(w*x+y*z),1-2*(x*x+y*y))
            corrected = self.adaptive.command(command,self.yaw(),self.body_velocity(),self.dt,roll)
            super().step(corrected,joint_offset,contact_callback)

    return WithAdaptiveGait
