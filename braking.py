"""Optional 50 Hz standing residual for the Holosoma 29-axis policy."""
import json
from pathlib import Path

import numpy as np


NAMES = ("pitch_speed", "roll_speed", "joint_damping", "target_lead",
         "step_down_time", "pitch_rate")


class BrakeController:
    """Command-preserving walking, then bounded low-level feedback when stopping."""
    def __init__(self, weights):
        if isinstance(weights, (str, Path)):
            stored = json.loads(Path(weights).read_text(encoding="utf-8"))
            if stored["format"] != "holosoma_braking_v1":
                raise ValueError("Unsupported Holosoma braking artifact")
            weights = [stored["parameters"][key] for key in NAMES]
        self.weights = np.asarray(weights, dtype=float)
        if self.weights.shape != (len(NAMES),) or not np.isfinite(self.weights).all():
            raise ValueError("Expected six finite brake weights")
        self.reset()

    def reset(self):
        self.previous_target = None
        self.filtered_velocity = np.zeros(2)
        self.last_walk = None
        self.elapsed = 0.

    def step(self, sim, command):
        cmd = np.asarray(command, dtype=float)
        target = sim.last_action * sim.action_scale
        derivative = (np.zeros_like(target) if self.previous_target is None
                      else target - self.previous_target)
        self.previous_target = target.copy()
        velocity = sim.body_velocity()[:2]
        self.filtered_velocity += .24 * (velocity - self.filtered_velocity)
        if np.linalg.norm(cmd[:2]) >= .01 or abs(cmd[2]) >= .01:
            self.elapsed = 0.
            self.last_walk = cmd.copy()
            return cmd, None
        if self.last_walk is None or not np.any(self.weights):
            return cmd, None
        self.elapsed += sim.dt
        pitch_speed, roll_speed, damping, lead, step_down_time, pitch_rate = self.weights
        if self.elapsed < step_down_time:
            # Finish the current support exchange with decreasing step length.
            cmd = self.last_walk * max(.035, 1 - self.elapsed / step_down_time)
        elif self.elapsed < -step_down_time:
            # A short counterstep shifts the support ahead of the moving body.
            cmd = np.r_[np.clip(-self.filtered_velocity * .75, -.36, .36), 0.]
        offset = np.clip(lead * derivative, -.10, .10)
        offset -= np.clip(damping * sim.data.qvel[6:] * sim.dt, -.05, .05)
        vx, vy = self.filtered_velocity
        pitch = np.clip(pitch_speed * vx + pitch_rate * sim.data.qvel[4], -.13, .13)
        roll = np.clip(-roll_speed * vy, -.10, .10)
        offset[[4, 10]] += pitch
        offset[[5, 11]] += roll
        return cmd, np.clip(offset, -.16, .16)


def wrapped_braking_simulator(base, weights):
    """Attach a residual to Holosoma or a transfer simulator; reset on every episode."""
    class BrakingSim(base):
        def __init__(self, *args, **kwargs):
            self.brake = BrakeController(weights)
            super().__init__(*args, **kwargs)

        def reset(self, *args, **kwargs):
            super().reset(*args, **kwargs)
            self.brake.reset()

        def step(self, command, joint_offset=None, contact_callback=None):
            internal, correction = self.brake.step(self, command)
            if correction is not None:
                joint_offset = correction if joint_offset is None else joint_offset + correction
            super().step(internal, joint_offset=joint_offset, contact_callback=contact_callback)
    return BrakingSim


wrapped_simulator = wrapped_braking_simulator
