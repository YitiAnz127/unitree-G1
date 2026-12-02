"""Fit Holosoma brake feedback on paired physical stop/hold/restart rollouts.

The 4-million seed block fits gains and the 5-million block selects a finalist.
Each candidate starts at exactly the same simulated and recurrent policy state.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco
import numpy as np

from braking import BrakeController, NAMES
from courses import make_course
from evaluate import DEFAULT_VISION
from holosoma_baseline.g1_sim import G1Sim, POLICY_PATH
from navigator import Navigator
from perception import Perception, scan_mujoco
from transfer_eval import PROFILES, TransferSim


BOUNDS = np.array([[-.4, .9], [-.4, .85], [-.15, 1.0], [-.35, 1.3],
                   [-.36, .36], [-.14, .14]])
ZERO = np.zeros(len(NAMES))


def scenario(job):
    seed, profile, weights, gait, vision = job
    course = make_course("depth_loss", seed)
    sim = TransferSim(PROFILES[profile], terrain_xml=course.xml, policy_path=gait)
    sim.reset(**course.reset_kwargs)
    nav, eye = Navigator(), Perception(vision)
    prelude = BrakeController(ZERO)
    current = np.zeros(3)
    for tick in range(250):
        if tick % 4 == 0:
            if not course.depth_valid(sim.data.time):
                break
            xyz = sim.data.qpos[:3].copy()
            yaw = sim.yaw()
            scan = scan_mujoco(sim.model, sim.data, xyz + [0, 0, .23], yaw,
                               ground_z=xyz[2]-.76)
            estimate = eye.predict(scan)
            estimate["near_drop"] = scan[:, 3] > 1.17
            current = nav.command((*xyz[:2], yaw), course.goal, estimate, sim.data.time)
        prelude.step(sim, current)
        G1Sim.step(sim, current)
    else:
        raise RuntimeError("The generated course never provided a stop request")
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    initial = np.empty(mujoco.mj_stateSize(sim.model, state_spec))
    mujoco.mj_getState(sim.model, sim.data, initial, state_spec)
    memory = {key: getattr(sim, key).copy() for key in ("phase", "last_action", "last_observation")}
    if sim.target_delay_ms:
        memory["queued_target"] = sim.queued_target.copy()
    standing = sim.standing
    until_end = (course.loss_interval[1] - sim.data.time) / sim.dt
    stop_ticks = int(4*np.ceil(until_end/4 - 1e-9))
    first_measured = int(np.ceil((course.loss_interval[0] + .60 - sim.data.time) / sim.dt - 1e-9))
    last_measured = int(np.ceil(until_end - 1e-9))-1
    results = []
    for candidate, params in enumerate(weights):
        mujoco.mj_setState(sim.model, sim.data, initial, state_spec)
        mujoco.mj_forward(sim.model, sim.data)
        for key, value in memory.items():
            setattr(sim, key, value.copy())
        sim.standing = standing
        brake = BrakeController(params)
        brake.last_walk = prelude.last_walk.copy()
        brake.previous_target = prelude.previous_target.copy()
        brake.filtered_velocity[:] = prelude.filtered_velocity
        path = [sim.data.qpos[:2].copy()]
        fallen = False
        for tick in range(stop_ticks + 75):
            external = np.zeros(3) if tick < stop_ticks else np.array([.55, 0, 0])
            internal, offsets = brake.step(sim, external)
            G1Sim.step(sim, internal, joint_offset=offsets)
            path.append(sim.data.qpos[:2].copy())
            if sim.fallen():
                fallen = True
                break
        xy = np.asarray(path)
        if fallen:
            drift, advance, resume = 2., 2., -1.
        else:
            # Same 0.60 s settling allowance as the fixed navigation protocol.
            drift = float(np.linalg.norm(xy[first_measured:last_measured+1]-xy[first_measured],
                                         axis=1).max())
            advance = float(np.linalg.norm(xy[:stop_ticks+1]-xy[0], axis=1).max())
            resume = float(xy[-1, 0]-xy[stop_ticks, 0])
        results.append(dict(seed=seed, profile=profile, candidate=candidate, fallen=fallen,
                            held=not fallen and drift <= .12, drift=drift, excursion=advance,
                            resumed=not fallen and resume >= .14, resume_m=resume))
    return results


def summary(rows):
    r = {}
    for setting in ("reference", "loaded_soft"):
        group = [p for p in rows if p["profile"] == setting]
        d = np.array([p["drift"] for p in group])
        r[setting] = dict(n=len(group), falls=sum(p["fallen"] for p in group),
                          passed=sum(p["resumed"] and p["held"] for p in group),
                          mean_drift=float(np.mean(d)), max_drift=float(d.max()),
                          mean_excursion=float(np.mean([p["excursion"] for p in group])))
    return r


def compare(rows):
    ref, loaded = rows["reference"], rows["loaded_soft"]
    return (ref["falls"] + loaded["falls"], -ref["passed"], -loaded["passed"],
            loaded["mean_drift"] + .25*loaded["max_drift"] + .50*ref["mean_drift"] +
            .12*(ref["mean_excursion"]+loaded["mean_excursion"]))


def panel(pool, population, seeds, gait, vision):
    jobs = [(int(s), p, list(population), gait, vision)
            for s in seeds for p in ("reference", "loaded_soft")]
    rows = [row for group in pool.map(scenario, jobs) for row in group]
    return [dict(weights=w.tolist(),
                 metrics=summary([r for r in rows if r["candidate"] == i]),
                 rows=[r for r in rows if r["candidate"] == i])
            for i, w in enumerate(population)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--population", type=int, default=18)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--train-seeds", type=int, default=7)
    p.add_argument("--selection-seeds", type=int, default=8)
    p.add_argument("--gait", type=Path, default=POLICY_PATH)
    p.add_argument("--vision", type=Path, default=DEFAULT_VISION)
    args = p.parse_args()
    if min(args.workers,args.train_seeds,args.selection_seeds,args.rounds) < 1 or args.population < 4:
        p.error("Use positive panel counts and at least four candidates.")
    rng = np.random.default_rng(4211617)
    train = 4211000+rng.choice(50000,args.train_seeds,replace=False)
    selection = 5211000+rng.choice(50000,args.selection_seeds,replace=False)
    previous = [ZERO, np.array([.18,.12,.35,.32,-.15,0.]),
                np.array([.3,.15,.5,.55,.16,0.])]
    history = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i in range(args.rounds):
            people = list(previous)
            for _ in range(args.population-len(people)):
                if i == 0:
                    w = rng.uniform(BOUNDS[:,0], BOUNDS[:,1])
                else:
                    center = previous[int(rng.integers(len(previous)))]
                    w = np.clip(center+rng.normal(size=len(NAMES))*np.ptp(BOUNDS,axis=1)*.14,
                                BOUNDS[:,0],BOUNDS[:,1])
                people.append(w)
            results = panel(pool, people, train, args.gait, args.vision)
            ranked = sorted(results,key=lambda row:compare(row["metrics"]))
            previous = [ZERO] + [np.asarray(r["weights"]) for r in ranked
                                 if np.any(r["weights"])][:min(3,args.population-1)]
            history.append(results)
            print(f'round {i+1} best {ranked[0]["metrics"]}',flush=True)
        finalists = panel(pool,previous,selection,args.gait,args.vision)
    baseline = finalists[0]
    ref0 = baseline["metrics"]["reference"]
    def preserves_nominal(result):
        r = result["metrics"]["reference"]
        return (r["passed"] >= ref0["passed"] and r["falls"] <= ref0["falls"]
                and r["mean_drift"] <= ref0["mean_drift"]+.012
                and r["max_drift"] <= ref0["max_drift"]+.025)
    chosen = min(filter(preserves_nominal,finalists), key=lambda row:compare(row["metrics"]))
    artifact = dict(format="holosoma_braking_v1", runtime_hz=50,
                    parameters=dict(zip(NAMES,chosen["weights"])), gait=Path(args.gait).name,
                    selection=chosen["metrics"])
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"braking.json").write_text(json.dumps(artifact,indent=2,allow_nan=False),encoding="utf-8")
    report = dict(train_seeds=train.tolist(),selection_seeds=selection.tolist(),
                  baseline=baseline["metrics"],chosen=chosen,finalists=finalists,training=history)
    (args.out/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(artifact),flush=True)


if __name__ == "__main__":
    main()
