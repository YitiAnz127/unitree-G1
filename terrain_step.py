"""Adapt clear-path forward speed using the G1's existing depth fan."""
import numpy as np

from perception import SECTOR_ANGLES


class StepApproach:
    """Detect a small, broad rise in the forward fan. All distances are metres."""

    def __init__(self):
        self.until = -1.

    def command(self, scan, command, now, distance, clear):
        """Call after navigation; clear must be false during a stop or avoidance."""
        cmd = np.asarray(command, dtype=float).copy()
        if not clear or cmd[0] < .35 or distance <= .65:
            self.until = -1.
            return cmd
        central = np.abs(SECTOR_ANGLES) <= np.deg2rad(10.1)
        depth = np.asarray(scan)[central, 2:]
        if not np.isfinite(depth).all():
            self.until = -1.
            return cmd
        # A shelf gives one jump in measured height and one flat pair.
        # Taking differences also cancels the common pelvis-height error.
        near, middle, far = depth.T
        rise = np.median(near-far)
        flat_pair = min(abs(np.median(near-middle)), abs(np.median(middle-far)))
        if .014 < rise < .055 and flat_pair < .008:
            self.until = now + 1.65
        if now < self.until:
            cmd[0] = max(cmd[0], .68)
        return cmd
