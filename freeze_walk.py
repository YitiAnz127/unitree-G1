"""Collect a selected G1 walking recipe and its weights in a portable directory."""
import argparse
import json
from pathlib import Path
import shutil

from policy_runtime import simulator_type


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args=p.parse_args()
    source=args.recipe.resolve(strict=True)
    spec=json.loads(source.read_text(encoding="utf8"))
    if spec.get("format")!="g1-feedback-v1":
        raise ValueError("Expected a G1 feedback-controller recipe")
    names={"actor":"gait.onnx","motion_feedback":"feedback.npz","braking":"braking.json",
           "navigator":"navigator.json","perception":"perception.onnx","terrain_preview":"preview.json",
           "stride_feedback":"stride.json"}
    files={key:(source.parent/spec[key]).resolve(strict=True) for key in names if spec.get(key)}
    if not {"actor","navigator","perception"} <= files.keys():
        raise ValueError("Specify the actor, navigator and perception explicitly in the release recipe")
    args.out.mkdir(parents=True, exist_ok=False)
    recipe={"format":spec["format"]}
    for key,src in files.items():
        shutil.copyfile(src,args.out/names[key])
        recipe[key]=names[key]
    dest=args.out/"gait.json"
    dest.write_text(json.dumps(recipe,indent=2)+"\n",encoding="utf8")
    sim=simulator_type(dest)(policy_path=dest)
    sim.step((.35,0.,0.))
    print(f"Loaded {dest} and produced {len(sim.last_action)} joint actions.")


if __name__=="__main__":
    main()
