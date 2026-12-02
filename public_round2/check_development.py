"""Compare RPL and the earlier command-calibrated Holosoma on fixed development scenarios."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from holosoma_baseline.g1_sim import G1Sim as HolosomaSim
from public_round2.g1_sim import G1Sim as RplSim, POLICY_PATH
from rough_eval import run


def flat(sim_cls, path):
    sim = sim_cls(policy_path=path)
    poses = []
    fell = False
    for _ in range(500):
        sim.step((.45,0.,0.))
        poses.append(sim.data.qpos[:2].copy())
        if sim.fallen():
            fell = True
            break
    poses = np.asarray(poses)
    return {"steps":len(poses),"command_mps":.45,"fell":fell,"final_xy":poses[-1].tolist(),
            "forward_speed_after_2s": float((poses[-1,0]-poses[99,0])/(len(poses)-100)/sim.dt)
            if len(poses)>100 else None}


if __name__ == "__main__":
    old = HERE.parent/"runs/command01/gait.onnx"
    result = {"flat":{name:flat(cls,path) for name,cls,path in
                     (("rpl",RplSim,POLICY_PATH),("command01",HolosomaSim,old))},
              "rough":{}}
    jobs = (("stairs",101), ("stairs",201), ("cross_slope",101), ("gravel",101))
    for name,cls,path in (("rpl",RplSim,POLICY_PATH),("command01",HolosomaSim,old)):
        result["rough"][name] = [run((kind,seed,path),sim_factory=cls) for kind,seed in jobs]
    path=HERE / "development_comparison.json"
    path.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("flat",result["flat"])
    for name,runs in result["rough"].items():
        print(name, [(r["kind"], r["seed"], r["passed"],r["fallen"]) for r in runs])
