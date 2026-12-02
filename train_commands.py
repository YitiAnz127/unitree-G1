"""Fit three command gains on real MuJoCo rollouts and fold them into a Holosoma ONNX."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
import yaml

from holosoma_baseline.g1_sim import G1Sim, HERE, POLICY_PATH
from train_gait import terrain

TRAIN = (41020, 41025, 41030, 41035)
VALID = (51244, 51249, 51254, 51259)
WINDOW = 25  # 0.5 s at 50 Hz
UNIT = (1., 1., 1.)


def observation_gain(gains):
    """Input gains are in command order vx, vy, wz. Derive feature indices from the preset."""
    with (HERE / "g1-29dof-loco.yaml").open(encoding="utf8") as stream:
        cfg = yaml.safe_load(stream)["observation"]
    offset, start = 0, {}
    for term in sorted(cfg["obs_dict"]["actor_obs"]):
        start[term] = offset
        offset += cfg["obs_dims"][term]
    indices = [start["command_lin_vel"], start["command_lin_vel"] + 1, start["command_ang_vel"]]
    if (offset, indices) != (100, [33, 34, 32]):
        raise ValueError("Unexpected locomotion observation layout")
    scale = np.ones(offset, dtype=np.float32)
    scale[indices] = gains
    return scale


def write_actor(gains, path):
    model = onnx.load(POLICY_PATH)
    graph = model.graph
    raw = graph.input[0].name
    name = "calibrated_command_observation"
    for node in graph.node:
        for i, source in enumerate(node.input):
            if source == raw:
                node.input[i] = name
    graph.initializer.append(numpy_helper.from_array(observation_gain(gains), "velocity_command_gains"))
    graph.node.insert(0, helper.make_node("Mul", [raw, "velocity_command_gains"], [name]))
    onnx.checker.check_model(model)
    onnx.save(model, path)


class CalibratedSession:
    """Apply the exported float32 input multiplication during candidate rollouts."""
    def __init__(self, sim):
        self.base = sim.session
        self.input_name = sim.input_name
        self.scale = observation_gain(UNIT)

    def run(self, outputs, inputs):
        raw = inputs[self.input_name]
        return self.base.run(outputs, {self.input_name: raw * self.scale})


@lru_cache(maxsize=4)
def make_sim(seed):
    xml, offset = terrain(seed, rough=True)
    sim = G1Sim(terrain_xml=xml)
    sim.session = CalibratedSession(sim)
    return sim, offset


def rollout(seed, gains):
    sim, offset = make_sim(seed)
    rng = np.random.default_rng(seed)
    direction = rng.choice([-1., 1.])
    sim.reset(yaw=rng.uniform(-.09, .09), z_offset=offset)
    # Begin with enough forward travel to reach the physical terrain feature.
    schedule = [(8, (.48, .0, .0)), (4, (.36, .16*direction, .22*direction)),
                (4, (.24, -.18*direction, -.24*direction)), (3, (-.20, .08*direction, .0)),
                (3, (.0, .0, .32*direction)), (4, (.0, .0, .0))]
    sim.session.scale = observation_gain(gains)
    err_sq, cross, measured_sq = np.zeros((3, 3))
    moving, stop_count = 0, 0
    stop_speed, stop_yaw = 0., 0.
    fallen = False
    for windows, cmd in schedule:
        desired = np.array(cmd)
        stopping = not desired.any()
        for win in range(windows):
            measured = np.zeros(3)
            for _ in range(WINDOW):
                sim.step(desired)
                if sim.fallen():
                    fallen = True
                    break
                measured += sim.body_velocity()
            if fallen:
                break
            if win == 0:  # allow 0.5 s for each commanded transition including the stop
                continue
            measured /= WINDOW
            if stopping:
                stop_count += 1
                stop_speed = max(stop_speed, float(np.linalg.norm(measured[:2])))
                stop_yaw = max(stop_yaw, abs(float(measured[2])))
            else:
                moving += 1
                err_sq += (measured - desired)**2
                cross += measured * desired
                measured_sq += measured**2
        if fallen:
            break
    mse = err_sq / max(moving, 1)
    stop_ok = bool(stop_count == 3 and stop_speed <= .12 and stop_yaw <= .20)
    return {"seed": seed, "fallen": fallen, "stop_ok": stop_ok, "stop_speed": stop_speed,
            "stop_yaw_rate": stop_yaw, "duration_s": float(sim.data.time), "windows": moving,
            "axis_mse": mse.tolist(), "cross": cross.tolist(), "measured_sq": measured_sq.tolist()}


def seed_batch(task):
    seed, candidates = task
    return [rollout(seed, gains) for gains in candidates]


def score(panel):
    axes = np.mean([r["axis_mse"] for r in panel], axis=0)
    stop = np.mean([r["stop_speed"]**2 + .4 * r["stop_yaw_rate"]**2 for r in panel])
    return float(np.dot(axes, [1., 1., .5]) + .3*stop)


def rank(row):
    return (sum(r["fallen"] for r in row["episodes"]),
            sum(not r["stop_ok"] for r in row["episodes"]), row["loss"])


def evaluate(pool, seeds, candidates):
    batches = list(pool.map(seed_batch, [(seed, candidates) for seed in seeds]))
    return [{"gains_vx_vy_wz": list(map(float, g)), "episodes": list(panel), "loss": score(panel)}
            for g, panel in zip(candidates, zip(*batches))]


def proposals(center, step, data):
    center = np.asarray(center)
    # Measured body velocities from training rollouts suggest the direction for a
    # joint update; axis probes still allow for cross-axis and terrain coupling.
    cross = np.sum([r["cross"] for r in data], axis=0)
    energy = np.sum([r["measured_sq"] for r in data], axis=0)
    fit = center * np.divide(cross, energy, out=np.ones(3), where=energy>.001)
    fit = center + np.clip(fit - center, -step, step)
    offsets = np.eye(3) * step
    candidates = np.vstack([center, fit, center + offsets, center - offsets])
    return np.unique(np.round(np.clip(candidates, .65, 1.5), 6), axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        identity = evaluate(pool, TRAIN, [UNIT])[0]
        best = identity
        rounds = [[identity]]
        for step in (.24, .12, .06):
            options = proposals(best["gains_vx_vy_wz"], step, best["episodes"])
            rows = evaluate(pool, TRAIN, options)
            best = min(rows, key=rank)
            rounds.append(rows)
            print("training", step, best["gains_vx_vy_wz"], rank(best), flush=True)
        shortlist = [UNIT] + [tuple(min(rows, key=rank)["gains_vx_vy_wz"]) for rows in rounds[1:]]
        validation = evaluate(pool, VALID, list(dict.fromkeys(shortlist)))
    selected = min(validation, key=rank)
    write_actor(selected["gains_vx_vy_wz"], args.out / "gait.onnx")
    report = {"method":"multiplicative velocity command calibration", "train_seeds":TRAIN,
              "validation_seeds":VALID, "window_seconds":.5, "gain_order":["vx","vy","wz"],
              "features":[33,34,32], "rounds":rounds, "validation":validation, "selected":selected}
    (args.out / "training.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("validation identity", rank(validation[0]), "selected", selected["gains_vx_vy_wz"],
          rank(selected), flush=True)


if __name__ == "__main__":
    main()
