"""Reproduce one native upstream G2 ground-profile episode on the published e24 dance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parent
UPSTREAM = BASE / "upstream"
ASSETS = BASE.parent / "unitree_baseline" / "assets"
CKPT = "e24_0355000"
CLIP = "shanshen_duosuomao_lean35kfs_pad2"
REPRO_REV = "f8f60d7bbdba68468c050ef100af02d752ca238e"
UNITREE_REV = "1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d"


def check_release():
    bundle = UPSTREAM / "deploy_artifacts" / CKPT
    hashes = {path.removeprefix("./"): sha for sha, path in
              (line.split(maxsplit=1) for line in (bundle / "SHA256SUMS").read_text().splitlines())}
    for path in [bundle / "policy.onnx", bundle / "deploy_config.json",
                 UPSTREAM / "deploy_artifacts" / "clips" / (CLIP + ".npz")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.relative_to(UPSTREAM).as_posix()]:
            raise ValueError(f"Released asset differs from upstream manifest: {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "tracking_result.json")
    args = parser.parse_args()
    check_release()
    sys.path.insert(0, str(UPSTREAM / "scripts" / "deploy"))
    # The G2 gate loads the official scene/robot/meshes from one directory. Keep the
    # shared asset checkout intact and make the same layout in a temporary directory.
    with TemporaryDirectory() as raw:
        local = Path(raw)
        shutil.copyfile(ASSETS / "g1_29dof.xml", local / "g1_29dof.xml")
        shutil.copytree(ASSETS / "meshes", local / "meshes")
        scene = local / "scene_29dof.xml"
        shutil.copyfile(BASE / scene.name, scene)
        os.environ.update(G1_UNITREE_XML=str(scene), SM_WAIST_COUPLING="1.4,0.95",
                          SM_WAIST_ROLL="range=0.72,damping=1.8", SM_IMU_MODEL="1",
                          SM_FALL_TILT_DEG="60", SM_VEL_CHECK_1KHZ="0")
        import sim2sim
        import onnxruntime

        settings = dict(sim2sim.PROFILES["ground"], ckpt=CKPT, clip=CLIP,
                        lat=0, kps=1.0, mass=0., fric=1.)
        result = sim2sim.strip(sim2sim.g2_run(settings))
        report = {"method":"upstream sim2sim.g2_run", "source_revision":REPRO_REV,
                  "unitree_revision":UNITREE_REV, "mujoco":sim2sim.mujoco.__version__,
                  "onnxruntime":onnxruntime.__version__, "waist_coupling":[1.4,.95],
                  "waist_roll_range":.72, "waist_roll_added_damping":1.8, "imu_model":True,
                  "physics_dt":.001, "control_dt":.02, "result":result}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps({k: result[k] for k in ("completed", "steps", "frames", "fall", "n_abort_steps",
           "track_rmse", "max_tilt_err_deg", "disp_err_m")}, indent=2))


if __name__ == "__main__":
    main()
