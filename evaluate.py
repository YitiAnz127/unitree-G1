"""Run a closed-loop 29-DoF G1 rollout on a seeded local navigation task."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from courses import CASES, make_course
from navigator import Navigator
from perception import Perception, scan_mujoco
from policy_runtime import simulator_type, navigation_artifacts
from unitree_baseline.g1_sim import POLICY_PATH

ROOT = Path(__file__).resolve().parent
DEFAULT_GAIT = ROOT / "holosoma_baseline/fastsac_g1_29dof.onnx"
DEFAULT_VISION = ROOT / "runs/vision01/perception.onnx"
DEV_SEEDS = (107, 219, 331)
TEST_SEEDS = (843019, 843271, 843613, 843929)


def run_case(kind, seed, gait, vision, *, mode="learned", on_frame=None, sim_factory=None,
             nav_factory=None):
    course = make_course(kind, seed)
    factory = simulator_type(gait) if sim_factory is None else sim_factory
    sim = factory(terrain_xml=course.xml, policy_path=gait)
    sim.reset(**course.reset_kwargs)
    nav_weights, recipe_vision = navigation_artifacts(gait)
    network = Perception(vision if vision is not None else (recipe_vision or DEFAULT_VISION))
    nav = Navigator(nav_weights) if nav_factory is None else nav_factory()
    command = np.zeros(3)
    estimate = None
    trace = []
    course.sample(sim)
    for step in range(1100):
        course.update(sim)
        if hasattr(sim, "depth_available"):
            sim.depth_available = course.depth_valid(sim.data.time)
        if step % 4 == 0:
            pos = sim.data.qpos[:3].copy()
            yaw = sim.yaw()
            # Estimate local ground from pelvis height. Do not expose scene geometry or labels.
            scan = scan_mujoco(sim.model, sim.data, pos+[0., 0., .23], yaw, ground_z=pos[2]-.76)
            if not course.depth_valid(sim.data.time):
                scan[:] = np.nan
            estimate = network.predict(scan)
            estimate["near_drop"] = scan[:,3] > 1.17
            if mode == "blind":
                estimate.update(obstacle=np.zeros(19), edge=np.zeros(19), stop=False)
            command = nav.command((*pos[:2], yaw), course.goal, estimate, sim.data.time)
        sim.step(command, contact_callback=course.record_contacts)
        row = course.sample(sim, command)
        if on_frame is not None:
            on_frame(sim, command, estimate)
        if step % 12 == 0:
            trace.append({k: round(float(row[k]), 4) for k in ("t","x","y","z")} |
                         {"cmd": np.round(command, 3).tolist(),
                          "edge": round(float(estimate["edge"][9]),3),
                          "range":round(float(estimate["clearance"][9]),3)})
        if sim.fallen() or row["upright"] < .50:
            break
        if kind != "edge" and np.linalg.norm(sim.data.qpos[:2]-course.goal) <= .28:
            if course.score()["passed"]:
                break
    result = course.score()
    result["trace"] = trace
    return result


def _run(job):
    kind, seed, gait, vision, mode = job
    return run_case(kind, seed, gait, vision, mode=mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--seeds", nargs="+", type=int, default=TEST_SEEDS)
    parser.add_argument("--gait", type=Path, default=DEFAULT_GAIT)
    parser.add_argument("--vision", type=Path, default=None)
    parser.add_argument("--mode", choices=("learned", "blind"), default="learned")
    parser.add_argument("--original-gait", action="store_true", help="Use Unitree's official flat-ground actor.")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    jobs = [(kind, seed, POLICY_PATH if args.original_gait else args.gait, args.vision, args.mode)
            for kind in args.cases for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_run, jobs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2, default=lambda x:x.item()), encoding="utf-8")
    for kind in args.cases:
        group = [r for r in rows if r["kind"] == kind]
        print(kind, sum(r["passed"] for r in group), "/", len(group),
              "unsafe", sum(r["unsafe"] for r in group), flush=True)


if __name__ == "__main__":
    main()
