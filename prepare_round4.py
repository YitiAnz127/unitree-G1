"""Rebuild the portable candidate recipes for the fourth training round."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from train_proprio_slope import write_actor


ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write_recipe(dst, source, replacements):
    spec=read(source)
    components={k:(source.parent/v).resolve(strict=True) for k,v in spec.items() if k!="format"}
    for k,path in replacements.items():
        if path is None:
            components.pop(k,None)
        else:
            components[k]=path.resolve(strict=True)
    result={"format":spec["format"]}
    for k,path in components.items():
        result[k]=Path(os.path.relpath(path,dst.parent)).as_posix()
    dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=ROOT/"runs/round4")
    p.add_argument("--trained",action="store_true",help="Also assemble cross-branch and ablation recipes")
    a=p.parse_args()
    run=a.run.resolve()
    dst=run/"candidates"
    dst.mkdir(exist_ok=True)
    parent=ROOT/"runs/round3/release/gait.json"
    previous=read(ROOT/"runs/round3/proprio/training.json")["selected"]["gains_vy_wz"]
    with np.load(run/"proprio/slope_estimator.npz",allow_pickle=False) as weights:
        params={k:weights[k] for k in ("mean","std","w0","b0","w1","b1","w2","b2")}
    write_actor(params,previous,ROOT/"holosoma_baseline/fastsac_g1_29dof.onnx",run/"proprio/prior_gains.onnx")
    for name,actor in (("new_actor",run/"proprio/gait.onnx"),("prior_gains",run/"proprio/prior_gains.onnx"),
                       ("vision_only",ROOT/"runs/round3/release/gait.onnx")):
        write_recipe(dst/(name+".json"),parent,{"actor":actor,"perception":run/"perception/perception.onnx"})
    if a.trained:
        preview=read(run/"preview/gait.json")
        stride=read(run/"stride/gait.json")
        preview_path=(run/"preview"/preview["terrain_preview"]) if "terrain_preview" in preview else None
        stride_path=(run/"stride"/stride["stride_feedback"]) if "stride_feedback" in stride else None
        write_recipe(dst/"preview_on_r3.json",dst/"vision_only.json",{"terrain_preview":preview_path})
        write_recipe(dst/"stride_preview.json",run/"preview/gait.json",{"stride_feedback":stride_path})
        write_recipe(dst/"blind_preview.json",run/"blind/gait.json",{"terrain_preview":preview_path})
        for key in ("rise_only","bank_only"):
            if preview_path is None:
                break
            w=read(preview_path)
            for n in w["parameters"]:
                bank=n.startswith("bank_")
                if (key=="rise_only" and bank) or (key=="bank_only" and not bank):
                    w["parameters"][n]=0.
            output=dst/(key+"_weights.json")
            output.write_text(json.dumps(w,indent=2)+"\n",encoding="utf8")
            write_recipe(dst/(key+".json"),run/"preview/gait.json",{"terrain_preview":output})


if __name__=="__main__":
    main()
