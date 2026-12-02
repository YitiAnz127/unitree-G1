"""Evaluate named vision weights on the same held-out, procedurally generated ray scenes."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from perception import make_network
from train_perception import evaluate, sample_data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",nargs="+",type=Path)
    p.add_argument("--seed",type=int,default=121212)
    p.add_argument("--scenes", type=int, default=200)
    p.add_argument("--views", type=int, default=32)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    data=sample_data(a.seed,a.scenes,a.views)
    rays,labels=(torch.from_numpy(x) for x in data[:2])
    rows=[]
    for path in a.weights:
        model=make_network().eval()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state_dict"])
        with torch.inference_mode():
            logits=model.logits(rays)
            bce=float(F.binary_cross_entropy_with_logits(logits,labels))
        rows.append({"weight":str(path),"bce":bce,"metrics":evaluate(model,data,"cpu")})
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps({"seed":a.seed,"scenes":a.scenes,"views":a.views,
                                 "sectors":len(rays),"models":rows},indent=2),encoding="utf8")
    print([(r["weight"],r["bce"]) for r in rows])


if __name__=="__main__":
    main()
