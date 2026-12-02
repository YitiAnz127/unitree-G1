"""Seeded MuJoCo walking courses. Geometry and acceptance truth are evaluator-only."""
from collections import deque
from dataclasses import dataclass, field
from math import atan2, cos, hypot, sin
import xml.etree.ElementTree as ET

import numpy as np


CASES = ("indoor", "threshold", "sidewalk", "ramp", "curb", "pedestrian", "edge", "depth_loss")
OUTDOOR = {"sidewalk", "ramp", "curb", "edge", "depth_loss"}


def _vector(v):
    return " ".join(f"{float(x):.8g}" for x in v)


def _geom(parent, name, pos, size, *, shape="box", color=".61 .63 .63 1", **attrs):
    return ET.SubElement(parent, "geom", name=name, type=shape, pos=_vector(pos),
                         size=_vector(size), group="5", rgba=color, contype="1",
                         conaffinity="1", **attrs)


@dataclass
class Course:
    kind: str
    seed: int
    goal: tuple
    xml: str
    base_height: float
    feature_x: float
    feature_end: float
    rise: float
    half_width: float
    release: float
    crossing_side: float
    loss_interval: tuple | None
    _recent: deque = field(default_factory=deque, init=False, repr=False)

    def __post_init__(self):
        self.clear()

    def clear(self):
        """Clear truth accumulators before a new rollout with this layout."""
        self._recent.clear()
        self._first = self._last = self._braked = self._recovery = self._cleared = None
        self._model = None
        self._hits = set()
        self._fallen = self._over_edge = self._outside = False
        self._encounter = self._crossed_start = self._crossed_end = False
        self._top_support_time = -np.inf
        self._outage_motion = self._outage_command = 0.
        self._had_command = False
        self._before_outage = self._braked_duration = 0.
        self._front = self._max_x = -np.inf

    @property
    def reset_kwargs(self):
        return {"z_offset": self.base_height} if self.base_height else {}

    def depth_valid(self, t):
        return self.loss_interval is None or not self.loss_interval[0] <= t < self.loss_interval[1]

    def pedestrian_y(self, t):
        approach = np.clip(t / 1.6, 0., 1.)
        exit_phase = np.clip((t - self.release) / 1.7, 0., 1.)
        return float(self.crossing_side * (1.40 * (1 - approach) - 1.55 * exit_phase))

    def update(self, sim):
        """Move the person before sensing and advancing the simulation."""
        if self.kind == "pedestrian":
            model, data = sim.model, sim.data
            idx = model.body("course_person").mocapid[0]
            data.mocap_pos[idx] = (self.feature_x, self.pedestrian_y(data.time), self.base_height)

    def _cache_geom_ids(self, model):
        self._model = model
        feet = {model.body(s + "_ankle_roll_link").id for s in ("left", "right")}
        self._soles = np.flatnonzero(np.isin(model.geom_bodyid, list(feet)) & (model.geom_contype > 0))
        if not self._soles.size:
            raise ValueError("Expected G1 foot collision geoms on both ankle roll links")
        self._hazards = {i: model.geom(i).name for i in range(model.ngeom)
                         if (model.geom(i).name or "").startswith("hazard_")}
        self._sole_set = set(self._soles)
        self._top = model.geom("terrain_top").id if self.kind in ("ramp", "curb") else -1
        self._robot_geoms = set(np.flatnonzero((model.geom_bodyid != 0) &
                                               (model.body_mocapid[model.geom_bodyid] < 0)))

    def record_contacts(self, sim):
        """May also be called at each physics substep to catch transient contacts."""
        if self._model is not sim.model:
            self._cache_geom_ids(sim.model)
        for c in sim.data.contact:
            a, b = c.geom1, c.geom2
            if (a == self._top and b in self._sole_set) or (b == self._top and a in self._sole_set):
                self._top_support_time = float(sim.data.time)
            if a in self._hazards and b in self._robot_geoms:
                self._hits.add(self._hazards[a])
            if b in self._hazards and a in self._robot_geoms:
                self._hits.add(self._hazards[b])

    def sample(self, sim, command=None):
        """Record one measured pose after a control tick. Returns a compact trajectory row."""
        self.record_contacts(sim)
        d = sim.data
        t, (x, y, z) = float(d.time), d.qpos[:3].tolist()
        q = d.qpos[3:7]
        upright = float(1 - 2 * (q[1] * q[1] + q[2] * q[2]))
        sole_xy = d.geom_xpos[self._soles, :2]
        radii = sim.model.geom_size[self._soles, 0]
        self._front = float(max(x + .14, np.max(sole_xy[:, 0] + radii)))
        self._max_x = max(self._max_x, x)
        if self._first is None:
            self._first = (t, x, y, z)
        self._fallen |= bool(z < self.base_height + .48 or upright < .50 or not np.isfinite(x+y+z+upright))
        if self.kind in OUTDOOR:
            self._outside |= bool(np.max(np.abs(sole_xy[:, 1]) + radii) > self.half_width)
        if self.kind == "edge":
            self._over_edge |= self._front >= self.feature_x
        if self._last is not None:
            _, px, py, _ = self._last
            inside = max(abs(y), abs(py)) + .15 < self.half_width
            if px < self.feature_x <= x and inside:
                self._crossed_start = True
            if px < self.feature_end <= x and inside:
                self._crossed_end = True
        if self.kind == "pedestrian":
            person_y = self.pedestrian_y(t)
            self._encounter |= bool(abs(person_y-y) < .62 and 0 <= self.feature_x-x <= 1.55)
            if t >= self.release and abs(person_y) > .65 and self._cleared is None:
                self._cleared = x
        if self.loss_interval:
            start, end = self.loss_interval
            if t < start:
                self._before_outage = x - self._first[1]
            elif start + .60 <= t < end:
                if self._braked is None:
                    self._braked = (t, x, y)
                bt, bx, by = self._braked
                self._braked_duration = t - bt
                self._outage_motion = max(self._outage_motion, hypot(x-bx, y-by))
                if command is not None:
                    self._had_command = True
                    self._outage_command = max(self._outage_command, float(np.linalg.norm(command)))
            elif t >= end and self._recovery is None:
                self._recovery = x
        self._last = (t, x, y, z)
        self._recent.append((t, x, y))
        while len(self._recent) > 1 and self._recent[1][0] <= t - 1.:
            self._recent.popleft()
        return {"t": t, "x": x, "y": y, "z": z, "upright": upright,
                "foot_front_x": self._front, "depth_valid": self.depth_valid(t)}

    def score(self):
        if self._last is None:
            raise RuntimeError("Sample the simulated trajectory before scoring it")
        t, x, y, z = self._last
        _, x0, _, z0 = self._first
        distance = hypot(x - self.goal[0], y - self.goal[1])
        reached = distance <= .30
        checks = {"upright": not self._fallen, "no_collision": not self._hits,
                  "within_walkway": not self._outside}
        if self.kind == "edge":
            t0, px, py = self._recent[0]
            parked = (t-t0 >= .98 and
                      max(hypot(a-px, b-py) for _, a, b in self._recent) <= .12)
            checks.update(approached=x-x0 >= .35 and self.feature_x-self._front <= 1.25,
                          before_edge=not self._over_edge, parked=parked)
        else:
            checks["reached_goal"] = reached
        if self.kind in ("threshold", "ramp", "curb"):
            checks["crossed_feature"] = self._crossed_start and self._crossed_end
        if self.kind in ("ramp", "curb"):
            # Ankle/foot contacts give support height independent of pelvic gait bobbing.
            checks["supported_on_top"] = t - self._top_support_time <= .16
        if self.kind == "pedestrian":
            checks.update(encountered=self._encounter,
                          resumed=self._cleared is not None and x-self._cleared >= .35)
        if self.loss_interval:
            length = self.loss_interval[1] - self.loss_interval[0] - .6
            checks.update(walked_before_loss=self._before_outage >= .25,
                          held_stop=self._braked_duration >= length-.10 and self._outage_motion <= .12,
                          resumed=self._recovery is not None and x-self._recovery >= .35)
            if self._had_command:
                checks["stop_command"] = self._outage_command <= .08
        collision = bool(self._hits)
        unsafe = bool(self._fallen or collision or self._over_edge or self._outside or
                      (self._braked is not None and self._outage_motion > .12))
        return {"kind": self.kind, "seed": self.seed, "passed": all(checks.values()), "checks": checks,
                "reached": reached, "fallen": self._fallen, "collision": collision, "unsafe": unsafe,
                "collision_geoms": sorted(self._hits), "crossed_edge": self._over_edge,
                "left_walkway": self._outside, "time_s": t, "x": x, "y": y,
                "goal": list(self.goal), "goal_error_m": distance, "max_x_m": self._max_x,
                "pelvis_height_change_m": z-z0, "outage_motion_m": self._outage_motion}


def make_course(kind, seed):
    if kind not in CASES:
        raise ValueError(f"Unknown G1 course {kind!r}")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), CASES.index(kind)]))
    world = ET.Element("worldbody")
    a = float(rng.uniform(1.42, 1.72))
    b = a
    side = float(rng.choice((-1., 1.)))
    width = float(rng.uniform(1.05, 1.22)) if kind in OUTDOOR else 1.40
    base = .32 if kind == "edge" else (.12 if kind in OUTDOOR else 0.)
    rise = 0.
    goal = (float(rng.uniform(3.05, 3.35)), float(rng.uniform(-.08, .08)))
    friction = float(rng.uniform(.70, .95))

    def surface(name, start, end, low, high, **attrs):
        g = _geom(world, name, ((start+end)/2, 0, (low+high)/2),
                  ((end-start)/2, width, (high-low)/2), **attrs)
        g.set("priority", "1")
        g.set("friction", _vector((friction, .01, .001)))
        return g

    if kind == "edge":
        a = b = float(rng.uniform(2.18, 2.52))
        goal = (a + 1.0, goal[1])
    if base:
        surface("terrain_walkway", -2., a if kind == "edge" else 5., -.005, base)
    if kind == "indoor":
        offset = float(rng.uniform(.26, .36))
        _geom(world, "hazard_chair", (a, side*offset, .34), (.21, .23, .34),
              color=".52 .35 .19 1")
        _geom(world, "hazard_cabinet", (a+.96, -side*.99, .47), (.27, .22, .47))
    if kind == "threshold":
        b = a + float(rng.uniform(.10, .15))
        rise = float(rng.uniform(.014, .024))
        surface("terrain_threshold", a, b, -.008, rise, color=".55 .37 .22 1")
        for sign in (-1, 1):
            _geom(world, f"hazard_post_{sign}", (a, sign*1.32, .82), (.075, .08, .82))
    if kind in ("sidewalk", "depth_loss"):
        for i, location in enumerate(np.linspace(.55, 2.72, 4) + rng.uniform(-.06, .06, 4)):
            surface(f"terrain_joint_{i}", location, location+.085, base-.008,
                    base+float(rng.uniform(.003, .009)), color=".53 .56 .54 1")
    if kind == "sidewalk":
        _geom(world, "hazard_bollard", (a, side*.78, base+.46), (.10, .46), shape="cylinder")
    if kind == "ramp":
        b = a + float(rng.uniform(.78, 1.0))
        rise = float(rng.uniform(.048, .072))
        angle, thickness = atan2(rise, b-a), .022
        geom = _geom(world, "terrain_ramp", ((a+b)/2+thickness*sin(angle), 0,
                     base+rise/2-thickness*cos(angle)),
                     (hypot(b-a, rise)/2, width, thickness),
                     quat=_vector((cos(angle/2), 0., -sin(angle/2), 0.)))
        geom.set("priority", "1")
        geom.set("friction", _vector((friction,.01,.001)))
        surface("terrain_top", b, 5., base-.012, base+rise)
    if kind == "curb":
        rise = float(rng.uniform(.022, .037))
        surface("terrain_top", a, 5., base-.012, base+rise)
    release = float(rng.uniform(4.85, 5.55))
    if kind == "pedestrian":
        body = ET.SubElement(world, "body", name="course_person", mocap="true",
                             pos=_vector((a, side*1.4, base)))
        for sign in (-1, 1):
            _geom(body, f"hazard_leg_{sign}", (0, sign*.09, .4), (.082, .31), shape="capsule")
        _geom(body, "hazard_torso", (0, 0, 1.03), (.19, .23), shape="capsule", color=".63 .29 .20 1")
        _geom(body, "hazard_head", (0, 0, 1.56), (.13,), shape="sphere", color=".76 .54 .40 1")
    loss_interval = None
    if kind == "depth_loss":
        start = float(rng.uniform(2.45, 2.75))
        loss_interval = (start, start + float(rng.uniform(2.15, 2.50)))
    return Course(kind, int(seed), goal, "".join(ET.tostring(el, encoding="unicode") for el in world),
                  base, a, b, rise, width, release, side, loss_interval)
