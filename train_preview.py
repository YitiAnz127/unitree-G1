"""Fit terrain-preview parameters using paired G1 rollouts on fresh physical layouts."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import evaluate
import rough_eval
import transfer_eval
import terrain_preview
import stride_control
from train_feedback_v3 import select_layouts


ROOT = Path(__file__).resolve().parent
VALID = {"rough": (57270137,57270261,57270413,57270573,57270703,57270891,57271031,57271179),
         "navigation": (57380101,57380303), "loaded": (57490137,57490383)}


def materialize(folder, source_file, weights, mode="preview"):
    folder.mkdir(parents=True,exist_ok=True)
    source = json.loads(source_file.read_text(encoding="utf8"))
    if source.get("format")!="g1-feedback-v1":
        raise ValueError("Expected a complete G1 feedback recipe")
    spec={"format":source["format"]}
    key="terrain_preview" if mode=="preview" else "stride_feedback"
    for name in ("actor","motion_feedback","braking","perception","navigator","terrain_preview","stride_feedback"):
        if name==key:
            continue
        if source.get(name):
            path=(source_file.parent/source[name]).resolve(strict=True)
            spec[name]=Path(os.path.relpath(path,folder)).as_posix()
    if np.any(weights):
        module=terrain_preview if mode=="preview" else stride_control
        module.save_weights(folder/(mode+".json"),weights)
        spec[key]=mode+".json"
    target=folder/"gait.json"
    target.write_text(json.dumps(spec,indent=2)+"\n",encoding="utf8")
    return target


def rough_return(r):
    def error(name,scale):
        return 2. if r[name] is None else min(2.,r[name]/scale)
    # A stable but slow climb needs a graded signal as well as the pass bit.
    return (3.*r["passed"]-7.*r["fallen"]+.7*r["checks"]["on_test_surface"]
            +.65*min(r["forward_distance_m"]/3.6,1.)
            -1.25*error("forward_speed_mae_mps",.17)-.85*error("max_lateral_error_m",.65)
            -.55*error("stop_drift_m",.12)-.35*error("turn_error_rad",.18))


def rollout(job):
    name,path,panel,case,seed,extended=job
    if panel=="rough":
        r=rough_eval.run((case,seed,path),extended=extended)
        row={k:r[k] for k in ("passed","fallen","checks","forward_distance_m","forward_speed_mae_mps",
                              "max_lateral_error_m","turn_error_rad","stop_drift_m")}
        row.update(reward=rough_return(r),unsafe=r["fallen"])
    else:
        if panel=="loaded":
            transfer=transfer_eval.run(("loaded_soft",case,seed,None,path))
            r=transfer["navigation"]
            fallen=transfer["fallen"]
        else:
            r=evaluate.run_case(case,seed,path,None)
            fallen=r["fallen"]
        passed=bool(r["passed"] and not fallen)
        unsafe=bool(r["unsafe"] or fallen)
        reward=3.*passed-7.*unsafe-.015*r["time_s"]+.5*np.mean(list(r["checks"].values()))
        row=dict(passed=passed,fallen=fallen,unsafe=unsafe,reward=float(reward))
    row.update(panel=panel,case=case,seed=seed,extended=extended)
    return name,row


def trials(pool, policies, tasks):
    jobs=[(name,path,*task) for name,path in policies.items() for task in tasks]
    result=defaultdict(list)
    for name,row in pool.map(rollout,jobs):
        result[name].append(row)
    return result


def stats(rows):
    panels={}
    for panel in ("rough","navigation","loaded"):
        group=[r for r in rows if r["panel"]==panel]
        if group:
            panels[panel]={"n":len(group),"passed":sum(r["passed"] for r in group),
                           "fallen":sum(r["fallen"] for r in group),"unsafe":sum(r["unsafe"] for r in group),
                           "return":float(np.mean([r["reward"] for r in group]))}
    weights={"rough":.68,"navigation":.20,"loaded":.12}
    score=sum(weights[p]*s["return"] for p,s in panels.items())/sum(weights[p] for p in panels)
    return {"panels":panels,"return":score,"n":len(rows),"passed":sum(r["passed"] for r in rows),
            "falls":sum(r["fallen"] for r in rows)}


def rank(s):
    guards=[v for k,v in s["panels"].items() if k!="rough"]
    rough=s["panels"]["rough"]
    return (-sum(v["unsafe"] for v in guards),-sum(v["n"]-v["passed"] for v in guards),
            -rough["fallen"],rough["passed"],s["return"])


def guard_tasks(nav_seeds,loaded_seeds):
    return ([("navigation",c,s,False) for c in evaluate.CASES for s in nav_seeds]+
            [("loaded",c,s,False) for c in transfer_eval.CASES for s in loaded_seeds])


def mine(pool, incumbent, teacher, gen, args, rng):
    rows=[]
    for kind in rough_eval.CASES:
        for j in range(args.pool_size):
            seed=args.seed_offset+56100001+gen*17039+j*137+rough_eval.CASES.index(kind)*893
            rows.append(("rough",kind,seed,j%3==2))
    measurements=trials(pool,{"incumbent":incumbent,"rpl":teacher},rows)
    selected=[]; records=[]
    for case in rough_eval.CASES:
        group=[]
        for i,task in enumerate(rows):
            if task[1]==case:
                group.append({"case":case,"seed":task[2],"extended":task[3],
                              "incumbent":measurements["incumbent"][i],"rpl":measurements["rpl"][i]})
        select_layouts(group,args.train_per_case,rng,gen)
        for r in group:
            if r["selected"]:
                selected.append(("rough",case,r["seed"],r["extended"]))
        records.extend(group)
    return selected,records


def dump(path,data):
    temporary=path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda x:x.item()),encoding="utf8")
    temporary.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--teacher",type=Path,default=ROOT/"public_round2/rpl_holosoma_model_19999.onnx")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--generations",type=int,default=16)
    p.add_argument("--population",type=int,default=14)
    p.add_argument("--pool-size",type=int,default=8)
    p.add_argument("--train-per-case",type=int,default=4)
    p.add_argument("--mode",choices=["preview","stride"],default="preview")
    p.add_argument("--seed-offset",type=int,default=0)
    args=p.parse_args()
    if args.generations<1 or args.population<5 or not 2<=args.train_per_case<=args.pool_size:
        p.error("invalid generation, population or terrain sample counts")
    base,teacher=args.base.resolve(strict=True),args.teacher.resolve(strict=True)
    module=terrain_preview if args.mode=="preview" else stride_control
    low,high=module.LOW,module.HIGH
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"curriculum").mkdir()
    rng=np.random.default_rng(520413+args.seed_offset)
    valid={k:tuple(s+args.seed_offset for s in seeds) for k,seeds in VALID.items()}
    validation=[("rough",c,s,i%4==3) for c in rough_eval.CASES for i,s in enumerate(valid["rough"])]
    validation+=guard_tasks(valid["navigation"],valid["loaded"])
    history=[]
    report={"algorithm":"paired CEM with physical return","mode":args.mode,"names":module.NAMES,
            "base_recipe":str(args.base),"teacher":str(args.teacher),"validation":validation,"history":history,
            "seed":520413+args.seed_offset,"population":args.population,"generations":args.generations,
            "pool_per_case":args.pool_size,"train_per_case":args.train_per_case}
    spread=(high-low)*.19
    center=module.INITIAL.copy()
    with TemporaryDirectory(dir=args.out) as tmp,ProcessPoolExecutor(max_workers=args.workers) as pool:
        work=Path(tmp)
        check=trials(pool,{"identity":base},validation)["identity"]
        best,best_weights=stats(check),module.ZERO.copy()
        report.update(initial_validation=best,selected={"generation":0,"weights":best_weights.tolist(),"validation":best})
        materialize(args.out,base,best_weights,args.mode)
        dump(args.out/"training.json",report)
        for gen in range(1,args.generations+1):
            tasks,records=mine(pool,args.out/"gait.json",teacher,gen,args,rng)
            dump(args.out/"curriculum"/f"generation_{gen:03}.json",records)
            half=(args.population-1)//2+1
            noise=rng.normal(size=(half,len(center)))*spread
            proposals=np.vstack([center,best_weights,center+np.stack((noise,-noise),axis=1).reshape(-1,len(center))])
            proposals=np.clip(proposals[:args.population],low,high)
            policies={str(i):materialize(work/str(i),base,w,args.mode) for i,w in enumerate(proposals)}
            results=trials(pool,policies,tasks)
            rough_stats={n:stats(rows) for n,rows in results.items()}
            top=sorted(policies,key=lambda n:rank(rough_stats[n]),reverse=True)[:3]
            shortlist=list(dict.fromkeys(top+["1"]))
            guards=trials(pool,{n:policies[n] for n in shortlist},
                          guard_tasks([args.seed_offset+56200033+gen*811],[args.seed_offset+56300049+gen*821]))
            guarded={n:stats(results[n]+guards[n]) for n in shortlist}
            order=sorted(shortlist,key=lambda n:rank(guarded[n]),reverse=True)
            winner=order[0]
            vrows=trials(pool,{winner:policies[winner]},validation)[winner]
            val=stats(vrows)
            if rank(val)>rank(best):
                best,best_weights=val,proposals[int(winner)].copy()
                report["selected"]={"generation":gen,"weights":best_weights.tolist(),"validation":best}
                materialize(args.out,base,best_weights,args.mode)
                dump(args.out/"best_validation.json",vrows)
            elite=proposals[[int(n) for n in order[:3]]]
            target=np.average(elite,axis=0,weights=[3,2,1])
            center=.25*center+.75*target
            spread=np.maximum((high-low)*.035,.68*spread+.32*elite.std(axis=0))
            history.append({"generation":gen,"winner_weights":proposals[int(winner)].tolist(),
                            "rough_population_mean":float(np.mean([v["return"] for v in rough_stats.values()])),
                            "training_mean_return":float(np.mean([v["return"] for v in guarded.values()])),
                            "training_best_return":max(v["return"] for v in guarded.values()),
                            "validation":val,"selected_generation":report["selected"]["generation"],
                            "candidates":{n:{"weights":w.tolist(),"rough":rough_stats[n],"mixed":guarded.get(n)}
                                          for n,w in zip(policies,proposals)}})
            dump(args.out/"training.json",report)
            print(f'generation {gen}: validation {val["return"]:.4f}, {val["passed"]}/{val["n"]}, '
                  f'falls {val["falls"]}, selected {report["selected"]["generation"]}',flush=True)
    report["completed"]=True
    dump(args.out/"training.json",report)


if __name__=="__main__":
    main()
