"""Adapt the last 29-action output of the official policy by MuJoCo rollout return."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import helper, numpy_helper

from unitree_baseline.g1_sim import G1Sim
from holosoma_baseline.g1_sim import G1Sim as HolosomaSim, POLICY_PATH as HOLOSOMA


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "unitree_baseline/assets/policy.onnx"
# Paired indices in the official policy order (deploy.yaml joint_ids_map).
PAIRS = ((0, 1), (9, 10), (13, 14), (3, 4))
TRAIN = (1352, 4261, 5498, 7315)
VALID = (16270, 16273, 16275, 16280)


def write_actor(params, path, backend="unitree"):
    model = onnx.load(HOLOSOMA if backend == "holosoma" else BASE)
    scale, bias = np.ones(29, np.float32), np.zeros(29, np.float32)
    pairs = ((0, 6), (3, 9), (4, 10), (1, 7)) if backend == "holosoma" else PAIRS
    for i, pair in enumerate(pairs):
        scale[list(pair)] += params[i]
        bias[list(pair)] = params[i + 4]
    # Hip roll has opposite signs on the left and right.
    bias[pairs[-1][1]] *= -1
    output = model.graph.output[0].name
    for node in model.graph.node:
        for i, name in enumerate(node.output):
            if name == output:
                node.output[i] = "unitree_action"
    model.graph.initializer.extend([numpy_helper.from_array(scale, "gait_gain"),
                                    numpy_helper.from_array(bias, "gait_bias")])
    model.graph.node.extend([helper.make_node("Mul", ["unitree_action", "gait_gain"], ["scaled_action"]),
                             helper.make_node("Add", ["scaled_action", "gait_bias"], [output])])
    onnx.checker.check_model(model)
    onnx.save(model, path)


def terrain(seed, rough=False):
    rng = np.random.default_rng(seed)
    layout = seed % 4
    mu = rng.uniform(0.65, 1.05)
    common = f'group="5" friction="{mu:.4f} .005 .0001"'
    if layout == 0:
        return "", 0.
    if layout == 1:
        angle = rng.uniform(2.8, 5.2)
        # Embedded leading edge and a continuous inclined walking surface.
        height = 1.8 * np.sin(np.deg2rad(angle))
        return f'<geom type="box" pos="2.4 0 {height-.045:.5f}" size="1.8 1.5 .045" quat="{np.cos(np.deg2rad(angle)/2):.7f} 0 {-np.sin(np.deg2rad(angle)/2):.7f} 0" {common}/>', 0.
    if layout == 2:
        h = rng.uniform(.042, .060)/2 if rough else .015
        return f'<geom type="box" pos="2.4 0 {h}" size="1.55 2 {h}" {common}/>', 0.
    heights = rng.uniform(.005, .042 if rough else .021, 7)
    return "".join(f'<geom type="box" pos="{.70+i*.34:.4f} 0 {h/2:.5f}" size=".168 1.7 {h/2:.5f}" {common}/>' for i, h in enumerate(heights)), 0.


def rollout(sim, seed, offset, rough=False):
    rng = np.random.default_rng(seed)
    sign = 1. if seed % 2 else -1.
    sim.reset(yaw=rng.uniform(-.12, .12), z_offset=offset)
    error = 0.
    count = 425 if rough else 350
    target = np.zeros(3)
    elapsed = 0
    for i in range(count):
        if i < 20:
            target[:] = (.14, 0., 0.)
        elif i < 180:
            target[:] = (.43, .04*sign, .09*sign)
        elif i < 285:
            target[:] = (.55, -.08*sign, -.15*sign)
        else:
            target[:] = (0. if rough else .16, 0., 0.)
        sim.step(target)
        velocity = np.asarray(sim.body_velocity())
        err = velocity - target
        error += float(np.dot(err*err, [1., .8, .27]))
        elapsed += 1
        if sim.fallen():
            break
    progress = float(sim.data.qpos[0])
    return {"seed": seed, "survival": elapsed/count,
            "tracking_mse": error/elapsed, "x": progress,
            "return": 2.5*elapsed/count - error/elapsed + .018*min(progress, 3.)}


def evaluate(args):
    params, seeds, backend = args
    rough = backend == "holosoma"
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "actor.onnx"
        write_actor(params, path, backend)
        rows = []
        for seed in seeds:
            xml, offset = terrain(seed, rough)
            sim_cls = HolosomaSim if rough else G1Sim
            sim = sim_cls(terrain_xml=xml, policy_path=str(path))
            rows.append(rollout(sim, seed, offset, rough))
        return {"params": list(map(float, params)), "episodes": rows,
                "mean_return": float(np.mean([r["return"] for r in rows]))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--backend", choices=("unitree","holosoma"), default="unitree")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(642811)
    center = np.zeros(8)
    sigma = np.array([.055, .055, .05, .04, .08, .10, .07, .035])
    if args.backend == "holosoma":
        sigma *= .65
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for generation in range(args.rounds):
            delta = rng.normal(size=(3, 8))*sigma*(.74**generation)
            pop = np.vstack((center, center + delta, center - delta)).clip(-.25, .25)
            rows = list(pool.map(evaluate, [(v, TRAIN, args.backend) for v in pop]))
            records.append(rows)
            center = np.array(max(rows, key=lambda row: row["mean_return"])["params"])
            print("generation", generation + 1, "best", max(r["mean_return"] for r in rows), flush=True)
        candidates = [np.zeros(8)] + [np.array(max(rows, key=lambda r:r["mean_return"])["params"]) for rows in records]
        unique = np.unique(np.array(candidates), axis=0)
        valid = list(pool.map(evaluate, [(v, VALID, args.backend) for v in unique]))
    selected = max(valid, key=lambda row: row["mean_return"])
    write_actor(selected["params"], args.out / "gait.onnx", args.backend)
    (args.out / "training.json").write_text(json.dumps({"backend":args.backend,"train_seeds":TRAIN,"validation_seeds":VALID,
        "generations":records,"validation":valid,"selected":selected}, indent=2), encoding="utf-8")
    print("selected", selected, flush=True)


if __name__ == "__main__":
    main()
