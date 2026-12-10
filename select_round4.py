"""Evaluate completed fourth-round candidates on the development split and freeze a challenger."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from select_walk_v3 import summarize


ROOT=Path(__file__).resolve().parent


def identity(path):
    if path.suffix==".onnx":
        files={"actor":path}
    else:
        spec=json.loads(path.read_text(encoding="utf8"))
        files={k:path.parent/v for k,v in spec.items() if k!="format"}
    return tuple((k,hashlib.sha256(files[k].read_bytes()).hexdigest()) for k in sorted(files))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path("runs/round4"))
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    run=a.run
    for name in ("preview","blind","stride"):
        if not json.loads((run/name/"training.json").read_text(encoding="utf8")).get("completed"):
            raise RuntimeError(f"Training is incomplete: {name}")
    subprocess.run([sys.executable,str(ROOT/"prepare_round4.py"),"--run",str(run),"--trained"],check=True)
    models={"r3":Path("runs/round3/release/gait.json"), "rpl":Path("public_round2/rpl_holosoma_model_19999.onnx")}
    for name in ("new_actor","prior_gains","preview_on_r3","stride_preview","blind_preview"):
        models[name]=run/"candidates"/(name+".json")
    models.update({name:run/name/"gait.json" for name in ("preview","blind","stride")})
    # Put individually trained branches before composites if their weights are identical.
    order=("r3","rpl","new_actor","prior_gains","preview","blind","stride","preview_on_r3","stride_preview","blind_preview")
    scores={}; seen={}
    for name in order:
        path=models[name]
        key=identity(path)
        if key in seen:
            scores[name]=dict(scores[seen[key]],name=name,identical_to=seen[key])
            continue
        seen[key]=name
        out=run/"selection"/name
        needed=[k for k in ("navigation","rough","transfer") if not (out/(k+".json")).exists()]
        if needed:
            subprocess.run([sys.executable,str(ROOT/"round2_eval.py"),"--gait",str(path),"--split","r4_selection",
                            "--panels",*needed,"--out",str(out),"--workers",str(a.workers)],check=True)
        scores[name]=summarize(out,"r4_selection")
    ranked=sorted(scores.values(),key=lambda r:r["rank"])
    chosen=next(r for r in ranked if r["name"] not in ("r3","rpl"))
    report={"split":"r4_selection","selected":chosen["name"],"recipe":str(models[chosen["name"]]),
            "ranking":ranked,"comparators":["r3","rpl"]}
    (run/"selected.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    subprocess.run([sys.executable,str(ROOT/"freeze_walk.py"),str(models[chosen["name"]]),
                    "--out",str(run/"challenger")],check=True)
    for r in ranked:
        print(r["name"],r["navigation"],r["rough"],r["rough_falls"],r["transfer"],flush=True)


if __name__=="__main__":
    main()
