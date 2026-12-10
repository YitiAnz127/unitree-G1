"""Paired R3/R4 sensor and slope losses on independent, identically sampled layouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from perception import make_network
from train_perception import evaluate, sample_data
from train_proprio_slope import EXPANDED_KINDS, FEATURES, collect


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=5)
    a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parent
    raw=root/"holosoma_baseline/fastsac_g1_29dof.onnx"
    gait=root/"runs/round3/release/gait.json"
    jobs=[(57510101+i,k,gait if (i//len(EXPANDED_KINDS))%3 else raw,"expanded")
          for i,k in enumerate(EXPANDED_KINDS*12)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(collect,jobs))
    xx=np.concatenate([r[2] for r in rows])
    yy=np.concatenate([r[3] for r in rows])
    labels=np.concatenate([np.repeat(r[1],len(r[3])) for r in rows])
    seed,scenes,views=4791003,240,40
    sample=sample_data(seed,scenes,views)
    rays,target=[torch.from_numpy(t) for t in sample[:2]]
    torch.set_num_threads(1)
    report={"proprio_first_seed":jobs[0][0],"proprio_layouts":len(rows),"proprio_rows":len(yy),
            "perception_seed":seed,"perception_layouts":scenes,"views":views,"sectors":len(rays),
            "models":{}}
    for name in ("round3","round4"):
        run=root/"runs"/name
        with np.load(run/"proprio/slope_estimator.npz",allow_pickle=False) as net:
            np.testing.assert_array_equal(net["features"],FEATURES)
            z=(xx-net["mean"])/net["std"]
            for layer in range(3):
                z=np.tanh(z@net[f"w{layer}"]+net[f"b{layer}"])
            err=np.rad2deg(np.abs(z[:,0]*net["angle_limit_rad"]-yy))
        model=make_network().eval()
        model.load_state_dict(torch.load(run/"perception/perception.pt",map_location="cpu",
                                         weights_only=True)["state_dict"])
        with torch.inference_mode():
            bce=F.binary_cross_entropy_with_logits(model.logits(rays),target).item()
        report["models"][name]={"slope_mae_deg":float(err.mean()),
                 "slope_mae_by_terrain":{str(k):float(err[labels==k].mean()) for k in np.unique(labels)},
                 "perception_bce":bce,"perception":evaluate(model,sample,"cpu")}
        print(name,float(err.mean()),bce,flush=True)
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    main()
