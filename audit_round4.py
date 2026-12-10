"""Run the frozen fourth-round comparisons, sensor ablation and previous navigation regressions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from prepare_round4 import write_recipe
from select_round4 import identity


ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path("runs/round4"))
    p.add_argument("--out",type=Path,default=Path("runs/round4/audit"))
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--parallel",type=int,default=3)
    a=p.parse_args()
    if min(a.workers,a.parallel)<1:
        p.error("Positive workers and parallelism required")
    report=json.loads((a.run/"selected.json").read_text(encoding="utf8"))
    frozen=a.run/"challenger/gait.json"
    if identity(frozen)!=identity(Path(report["recipe"])):
        raise ValueError("The frozen challenger no longer matches the selected development candidate")
    a.out.mkdir(parents=True,exist_ok=True)
    spec=json.loads(frozen.read_text(encoding="utf8"))
    policies={"round4":frozen,"round3":Path("runs/round3/release/gait.json"),
              "rpl":Path("public_round2/rpl_holosoma_model_19999.onnx")}
    if "terrain_preview" in spec:
        ablation=a.out/"no_preview.json"
        write_recipe(ablation,frozen,{"terrain_preview":None})
        policies["no_preview"]=ablation
    else:
        policies["range_preview"]=a.run/"preview/gait.json"
    info={k:dict(identity(p)) for k,p in policies.items()}
    lock=a.out/"frozen_weights.json"
    if lock.exists() and info!=json.loads(lock.read_text(encoding="utf8")):
        raise ValueError("The policy bytes differ from the previous audit; choose a new --out")
    lock.write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
    jobs=[]
    for name,path in policies.items():
        panels=("navigation","rough","transfer") if name in ("round3","round4","rpl") else ("rough",)
        jobs.append(("r4_final",name,path,panels,a.out/"standard"/name))
        jobs.append(("r4_extended",name,path,("rough",),a.out/"extended"/name))
    for split,panels in (("holdout",("navigation",)),("confirmation",("navigation",)),
                         ("r3_final",("navigation","rough","transfer"))):
        jobs.append((split,"regression",frozen,panels,a.out/"regression"/split))

    def execute(job):
        split,name,path,panels,dst=job
        pending=[panel for panel in panels if not (dst/(panel+".json")).exists()]
        if pending:
            command=[sys.executable,str(ROOT/"round2_eval.py"),"--split",split,"--gait",str(path),
                     "--out",str(dst),"--panels",*pending,"--workers",str(a.workers)]
            result=subprocess.run(command,check=True,stdout=subprocess.PIPE,text=True)
            print(name,split,result.stdout.strip().replace("\n"," | "),flush=True)
    with ThreadPoolExecutor(max_workers=a.parallel) as pool:
        list(pool.map(execute,jobs))
    first=a.out/"regression/first32.json"
    if not first.exists():
        subprocess.run([sys.executable,str(ROOT/"evaluate.py"),"--gait",str(frozen),
                        "--workers",str(a.workers),"--out",str(first)],check=True)


if __name__=="__main__":
    main()
