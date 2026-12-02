import math
import json
from pathlib import Path

import numpy as np

from perception import SECTOR_ANGLES


NAV_NAMES = ("clearance_m", "lateral_gain", "lateral_limit", "near_speed",
             "brake_lookahead", "release_time", "static_wait")
NAV_INITIAL = np.array([.46, 1.05, .32, .30, .84, .12, 4.6])
NAV_LOW = np.array([.36, .60, .23, .16, .58, .0, 3.8])
NAV_HIGH = np.array([.61, 1.65, .43, .44, 1.13, .38, 6.2])


def load_navigation_weights(weights):
    if isinstance(weights, (str, Path)):
        obj = json.loads(Path(weights).read_text(encoding="utf-8"))
        if obj.get("format") != "g1-navigation-v3":
            raise ValueError("Unrecognized G1 navigation weights")
        if obj["controller"] == "baseline":
            return None
        if obj["controller"] != "range_feedback":
            raise ValueError("Unrecognized G1 navigation controller")
        weights = [obj["parameters"][k] for k in NAV_NAMES]
    w = np.asarray(weights, dtype=float)
    if w.shape != NAV_INITIAL.shape or not np.isfinite(w).all() or (w < NAV_LOW).any() or (w > NAV_HIGH).any():
        raise ValueError("Invalid G1 navigation gains")
    return w


class Navigator:
    """Point-goal control from a simulated localization estimate and local range fan."""

    def __init__(self, weights=None):
        self.weights = None if weights is None else load_navigation_weights(weights)
        self.obstacle_track = None
        self.centered_since = None
        self.edge_frames = 0
        self.edge_hold = 0
        self.avoid = 0
        self.avoid_until = -1.
        self.heading_ref = None
        self.last_object = None
        self.moving_until = -1.

    def command(self, pose, goal, estimate, now):
        x, y, yaw = pose
        dx, dy = goal[0]-x, goal[1]-y
        distance = math.hypot(dx, dy)
        if self.heading_ref is None:
            self.heading_ref = math.atan2(dy, dx)
        heading_error = math.remainder(self.heading_ref-yaw, 2*math.pi)
        c, s = math.cos(yaw), math.sin(yaw)
        forward, lateral = c*dx+s*dy, -s*dx+c*dy
        if estimate["stop"]:
            return np.zeros(3)
        central = np.abs(SECTOR_ANGLES) < .19
        edge = np.sum((estimate["edge"] > .58) & central & estimate["near_drop"]) >= 2
        self.edge_frames = self.edge_frames + 1 if edge else 0
        if self.edge_frames >= 2:
            self.edge_hold = 10
        else:
            self.edge_hold = max(self.edge_hold-1, 0)
        if self.edge_hold or distance <= .23:
            return np.zeros(3)

        # Obstacle surface points in heading axes, estimated only from range returns.
        r = estimate["clearance"]
        px, py = r*np.cos(SECTOR_ANGLES), r*np.sin(SECTOR_ANGLES)
        seen = (estimate["obstacle"] > .45) & (px > -.04) & (px < 1.5)
        near = seen & (np.abs(py) < .59)
        vx = float(np.clip(1.15*forward, -.35, .56))
        vy = float(np.clip(.95*lateral, -.30, .30))
        if self.weights is not None:
            vx,vy = self._range_feedback(px,py,seen,vx,vy,x,y,c,s,now)
            return np.array([vx, vy, np.clip(1.45*heading_error, -.20, .20)])
        if np.any(near):
            nearest = np.min(px[near])
            front = seen & (np.abs(py)<.85) & (px < nearest+.36)
            mid = (np.min(py[front])+np.max(py[front]))*.5
            loc = np.array([x + c*nearest-s*mid, y + s*nearest+c*mid])
            if self.last_object is None or np.linalg.norm(loc-self.last_object[1]) > .75:
                self.last_object = (now, loc)
            elif now-self.last_object[0] > .30:
                delta = loc-self.last_object[1]
                if abs(delta[1]) > .14:
                    self.moving_until = now+2.4
                self.last_object = (now, loc)
            if ((abs(mid)<.11 and nearest < 1.12) or
                    (now < self.moving_until and nearest < 1.28 and abs(mid)<.53)):
                return np.zeros(3)
            self.avoid = -1 if mid > 0 else 1
            self.avoid_until = now + .24
            toward = np.min(self.avoid * (-py[front]))
            correction = float(np.clip((.49-toward)*.85, 0, .30))
            # Keep the goal's lateral command when it leads away from the obstacle.
            # Replacing it with a weak repulsion delays recentering at the next obstacle.
            vy = self.avoid * max(correction, self.avoid * vy)
            if nearest < .82 and toward < .38:
                vx = min(vx, .32)
        elif now < self.avoid_until:
            vy = .16*self.avoid
        else:
            self.avoid = 0
        return np.array([vx, vy, np.clip(1.45*heading_error, -.20, .20)])

    def _range_feedback(self, px, py, seen, vx, vy, x, y, c, s, now):
        margin,gain,side_limit,slow,lookahead,release,wait = self.weights
        hits = np.flatnonzero(seen)
        if hits.size:
            # Segment separate surfaces before inferring motion from their world positions.
            breaks = np.flatnonzero((np.diff(hits) > 1) |
                                    (np.hypot(np.diff(px[hits]),np.diff(py[hits])) > .46)) + 1
            groups = [g for g in np.split(hits,breaks) if np.min(np.abs(py[g])) < margin+.14]
        else:
            groups = []
        if not groups:
            self.centered_since = None
            if now < self.avoid_until:
                return vx, self.avoid*.13
            self.obstacle_track = None
            self.moving_until = -1.
            return vx,vy
        group = min(groups, key=lambda g: float(px[g].min()))
        nearest = float(px[group].min())
        lo, hi = float(py[group].min()), float(py[group].max())
        mid = (lo+hi)*.5
        # Track points in fixed world axes, using elapsed time rather than update count.
        local_x = float(np.median(px[group]))
        pos = np.array([x+c*local_x-s*mid, y+s*local_x+c*mid])
        track = self.obstacle_track
        switched = track is None or np.linalg.norm(pos-track[1]) > .52
        if switched:
            self.obstacle_track = (now,pos)
            self.moving_until = -1.
            self.centered_since = None
            self.avoid = 0
        elif now-track[0] >= .32:
            du = pos-track[1]
            transverse = -s*du[0]+c*du[1]
            if abs(transverse) > .14 and transverse*mid < 0:
                self.moving_until = now+2.2
            self.obstacle_track = (now,pos)
        centered = abs(mid)<.12 and nearest<1.14
        self.centered_since = ((now if self.centered_since is None else self.centered_since)
                               if centered else None)
        if (centered and now-self.centered_since<wait) or (
                now<self.moving_until and abs(mid)<.54 and nearest<1.25):
            return 0.,0.
        if abs(mid)>.10 or self.avoid==0:
            if abs(mid)>.05:
                self.avoid = -1 if mid>0 else 1
            else:
                # Resolve a symmetric static blockage by the free range on each side.
                right = float(np.min(np.hypot(px[1:7],py[1:7])))
                left = float(np.min(np.hypot(px[12:18],py[12:18])))
                self.avoid = 1 if left>=right else -1
        self.avoid_until = now+release
        clearance = lo if self.avoid<0 else -hi
        needed = float(np.clip((margin-clearance)*gain,0,side_limit))
        vy = self.avoid*max(needed,self.avoid*vy)
        # As a second object enters the forward corridor, constrain movement toward it.
        # Sideways room is the nearest surface on that side minus a body envelope.
        for other in groups:
            if other is group or float(np.min(px[other])) > lookahead:
                continue
            side = np.sign(vy)
            side_clearance = float(np.min(side*py[other]))
            if side_clearance > 0:
                vy = side*min(abs(vy),max(0.,(side_clearance-margin+.06)*1.4))
        if nearest<lookahead and clearance<margin-.08:
            vx = min(vx,slow)
        return vx,vy


