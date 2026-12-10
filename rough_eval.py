"""Independent blind G1 benchmark. Forward 0.55 m/s, turn ±0.18 rad/s, then stop.

The three surfaces are fixed protruding stones (not loose gravel), a transverse
slope, and three full-width stair risers. Each actuator command depends only
on the clock. Geometry and contact measurements are used only for scoring.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

CASES = ("gravel", "cross_slope", "stairs")
TEST_SEEDS = (7208339, 7208753, 7208917, 7209341)
FORWARD = .55
TURN_RATE = .18
LIMITS = {"minimum_forward_distance_m": 2.75, "maximum_centerline_error_m": .65,
          "maximum_speed_mae_mps": .17, "maximum_turn_angle_error_rad": .18,
          "maximum_stop_drift_m": .12, "minimum_gravel_stones_contacted": 3}


def vector(v):
    return " ".join(f"{float(x):.8g}" for x in v)


def surface(kind, seed, *, extended=False):
    rng = np.random.default_rng(np.random.SeedSequence((seed, CASES.index(kind))))
    world = ET.Element("worldbody")
    z0 = slope = 0.
    stair_edges, stair_tops = [], []
    geometry = {}
    friction = float(rng.uniform(.55, 1.00) if extended else rng.uniform(.72, .92))

    def geom(name, pos, size, shape="box", **attrs):
        ET.SubElement(world, "geom", name=name, type=shape, pos=vector(pos), size=vector(size),
                      group="5", friction=vector((friction,.01,.001)), priority="1",
                      rgba=".48 .49 .47 1", **attrs)

    if kind == "gravel":
        heights = []
        for row, x in enumerate(np.linspace(.50, 2.55, 14)):
            for col, y in enumerate(np.linspace(-.74, .74, 10)):
                rx, ry = rng.uniform(.055,.095,2)
                rz = float(rng.uniform(.038,.055))
                h = float(rng.uniform(.008,.050) if extended else rng.uniform(.010,.038))
                geom(f"stone_{row}_{col}", (x+rng.uniform(-.04,.04),y+rng.uniform(-.035,.035), h-rz),
                     (rx,ry,rz), "ellipsoid", euler=vector((0,0,rng.uniform(0, math.pi))))
                heights.append(h)
        geometry = {"stone_count":len(heights), "protrusion_m":[min(heights),max(heights)]}
    elif kind == "cross_slope":
        slope = float(rng.choice((-1,1)) * (rng.uniform(3,10) if extended else rng.uniform(4,8)))
        angle = math.radians(slope)
        z0, half_thickness = .26, .055
        # Rotate the top face about x and translate its NORMAL to the desired height.
        geom("crossfall", (2., half_thickness*math.sin(angle), z0-half_thickness*math.cos(angle)),
             (4.,1.25,half_thickness), quat=vector((math.cos(angle/2),math.sin(angle/2),0,0)))
        geometry = {"slope_deg":slope}
    else:
        edge, z = float(rng.uniform(.62,.74)), 0.
        for j in range(3):
            rise = float(rng.uniform(.035,.095) if extended else rng.uniform(.04,.08))
            z += rise
            end = edge + float(rng.uniform(.30,.55) if extended else rng.uniform(.37,.49)) if j < 2 else 6.
            geom(f"stair_{j}", ((edge+end)/2,0,(z-.01)/2), ((end-edge)/2,.95,(z+.01)/2))
            stair_edges.append(edge)
            stair_tops.append(z)
            edge = end
        geometry = {"riser_x_m":stair_edges, "riser_heights_m":np.diff([0.]+stair_tops).tolist()}

    def support(x, y):
        if kind == "cross_slope":
            return z0 + y*math.tan(math.radians(slope))
        if kind == "stairs" and x >= stair_edges[0]:
            return stair_tops[np.searchsorted(stair_edges,x,side="right")-1]
        return 0.

    return "".join(ET.tostring(g,encoding="unicode") for g in world), z0, support, geometry, friction


def run(job, sim_factory=None, *, on_frame=None, extended=False):
    kind, seed, gait = job
    gait = Path(gait).resolve()
    if sim_factory is None:
        from policy_runtime import simulator_type
        sim_factory = simulator_type(gait)
    xml,z0,support,geometry,friction = surface(kind,seed,extended=extended)
    sim = sim_factory(terrain_xml=xml, policy_path=gait)
    sim.reset(z_offset=z0)
    m, d = sim.model, sim.data
    feet = {m.body(side+"_ankle_roll_link").id for side in ("left","right")}
    sole_ids = set(np.flatnonzero(np.isin(m.geom_bodyid,list(feet)) & (m.geom_contype>0)))
    targets = {i:m.geom(i).name for i in range(m.ngeom)
               if (m.geom(i).name or "").startswith(("stone_","stair_","crossfall"))}
    touched = set()

    def contact(_):
        for c in d.contact:
            if c.geom1 in sole_ids and c.geom2 in targets:
                touched.add(targets[c.geom2])
            elif c.geom2 in sole_ids and c.geom1 in targets:
                touched.add(targets[c.geom1])

    # Balance at rest, walk seven seconds, turn in place for two seconds, settle for two.
    sign = 1 if np.random.default_rng(seed).integers(2) else -1
    xy, yaw = [d.qpos[:2].copy()], [sim.yaw()]
    fallen = False
    if on_frame is not None:
        on_frame(sim)
    for tick in range(575):
        cmd = (FORWARD,0.,0.) if 25<=tick<375 else ((0.,0.,sign*TURN_RATE) if 375<=tick<475 else (0.,0.,0.))
        sim.step(cmd,contact_callback=contact)
        x,y,z = d.qpos[:3]
        xy.append(d.qpos[:2].copy())
        yaw.append(sim.yaw())
        if on_frame is not None:
            on_frame(sim)
        if sim.fallen() or not np.isfinite(d.qpos).all() or z-support(x,y)<.45:
            fallen = True
            break
    pos = np.asarray(xy)
    headings = np.unwrap(yaw)
    # Mean absolute forward tracking error over 0.50 s bins in heading axes,
    # excluding the first 0.50 s of commanded walking.
    speed_errors = []
    for i in range(50,min(375,len(pos)-25),25):
        direction = np.array((math.cos(headings[i]),math.sin(headings[i])))
        speed_errors.append(abs((pos[i+25]-pos[i]) @ direction/.5 - FORWARD))
    speed_mae = float(np.mean(speed_errors)) if speed_errors else None
    distance = float(pos[min(len(pos)-1,375),0] - pos[min(len(pos)-1,25),0])
    lateral = float(np.max(np.abs(pos[:,1])))
    turn = float(headings[475]-headings[375]) if len(pos)>475 else None
    turn_error = None if turn is None else abs(turn-2*TURN_RATE*sign)
    # Give 0.60 s to brake before measuring the final 1.40 s of station keeping.
    drift = float(np.linalg.norm(pos[505:]-pos[505],axis=1).max()) if len(pos)==576 else None
    exposure = (len(touched)>=LIMITS["minimum_gravel_stones_contacted"] if kind=="gravel" else
                ("crossfall" in touched if kind=="cross_slope" else "stair_2" in touched))
    checks = {"upright":not fallen, "on_test_surface":exposure,
              "progress":distance>=LIMITS["minimum_forward_distance_m"],
              "within_lane":lateral<=LIMITS["maximum_centerline_error_m"],
              "speed":speed_mae is not None and speed_mae<=LIMITS["maximum_speed_mae_mps"],
              "turn":turn_error is not None and turn_error<=LIMITS["maximum_turn_angle_error_rad"],
              "stop":drift is not None and drift<=LIMITS["maximum_stop_drift_m"]}
    return dict(kind=kind, seed=seed, passed=all(checks.values()), checks=checks, fallen=fallen,
                duration_s=float(d.time), geometry=geometry, friction=friction, foot_contact_geoms=sorted(touched),
                forward_distance_m=distance, max_lateral_error_m=lateral, forward_speed_mae_mps=speed_mae,
                target_turn_rad=2*TURN_RATE*sign, actual_turn_rad=turn, turn_error_rad=turn_error,
                stop_drift_m=drift)


def main():
    from evaluate import DEFAULT_GAIT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gait",type=Path,default=DEFAULT_GAIT)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cases",choices=CASES,nargs="+",default=CASES)
    p.add_argument("--seeds",type=int,nargs="+",default=TEST_SEEDS)
    args = p.parse_args()
    if args.workers<1:
        p.error("--workers must be positive")
    jobs = [(k,seed,args.gait) for k in args.cases for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=min(len(jobs),args.workers)) as pool:
        rows = list(pool.map(run,jobs))
    result = {"protocol":"g1_blind_rough_v1","gait":str(args.gait),
              "forward_speed_mps":FORWARD,"turn_rate_radps":TURN_RATE,"limits":LIMITS,"rows":rows}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    for k in args.cases:
        group = [r for r in rows if r["kind"]==k]
        print(k,sum(r["passed"] for r in group),"/",len(group),"falls",sum(r["fallen"] for r in group))


if __name__ == "__main__":
    main()
