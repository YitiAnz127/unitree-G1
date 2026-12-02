"""Fit and select a local G1 navigator using paired MuJoCo rollouts.

Scene identity and layout seeds are used only by the evaluator. The navigator
receives the target, simulated odometry and the learned range-fan estimate.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from courses import CASES
from evaluate import DEFAULT_VISION, run_case
from navigator import NAV_HIGH, NAV_INITIAL, NAV_LOW, NAV_NAMES, Navigator


def episode(job):
    case,seed,weights,gait,vision = job
    # The narrowest horizontal return to the ray origin is a clearance proxy.
    # It is supplemental; the evaluator separately detects actual robot contacts.
    closest = 4.0
    samples = 0
    def observe(sim,command,estimate):
        nonlocal closest,samples
        samples += 1
        if samples % 4 == 1:
            valid = estimate["valid"]
            if np.any(valid):
                closest = min(closest,float(np.min(estimate["clearance"][valid])))
    result = run_case(case,seed,gait,vision,nav_factory=lambda:Navigator(weights),on_frame=observe)
    row = {k:result[k] for k in ("kind","seed","passed","unsafe","fallen","collision",
                                 "time_s","goal_error_m","checks","collision_geoms")}
    row["min_range_m"] = closest
    # Safety and task completion dominate, with progress/time to distinguish
    # near ties and small differences in obstacle margin.
    progress = 1.-min(1.,result["goal_error_m"]/max(.1,np.linalg.norm(result["goal"])))
    row["reward"] = float(8*row["passed"] - 14*row["unsafe"] - 6*row["fallen"]
                       + 1.8*progress - .07*row["time_s"] + .55*min(closest,.75))
    return row


def run_panel(pool, candidates, cases, gait, vision):
    jobs = [(case,seed,w,gait,vision) for w in candidates for case,seed in cases]
    rows = list(pool.map(episode,jobs))
    return [rows[i:i+len(cases)] for i in range(0,len(rows),len(cases))]


def stats(rows):
    return dict(n=len(rows), passed=sum(int(r["passed"]) for r in rows),
                unsafe=sum(int(r["unsafe"]) for r in rows), falls=sum(int(r["fallen"]) for r in rows),
                collisions=sum(int(r["collision"]) for r in rows),
                reward=float(np.mean([r["reward"] for r in rows])),
                mean_time_s=float(np.mean([r["time_s"] for r in rows])),
                min_ray_m=float(min(r["min_range_m"] for r in rows)))


def accuracy_key(rows):
    indoors = [r for r in rows if r["kind"]=="indoor"]
    return (-sum(int(r["unsafe"]) for r in rows),sum(int(r["passed"]) for r in rows),
            sum(int(r["passed"]) for r in indoors),float(np.mean([r["reward"] for r in rows])))


def preserves(cand,base):
    # Do not exchange an individually safe baseline trajectory for a new hazard.
    if any(x["unsafe"] and not y["unsafe"] for x,y in zip(cand,base)):
        return False
    for kind in CASES:
        new = [r for r in cand if r["kind"]==kind]
        old = [r for r in base if r["kind"]==kind]
        if sum(int(r["passed"]) for r in new)<sum(int(r["passed"]) for r in old):
            return False
    return True


def teach_panel(archive,rng,indoor_count):
    tasks = []
    for case,n in (("indoor",indoor_count),("pedestrian",max(2,indoor_count//2))):
        rows = sorted((r for r in archive if r["kind"]==case),key=lambda r:r["reward"])
        hard = rows[:max(1,n//2)]
        other = [rows[i] for i in rng.choice(np.arange(len(hard),len(rows)),n-len(hard),False)]
        tasks.extend((case,r["seed"]) for r in hard+other)
    return tasks


def serial(obj):
    return obj.item() if isinstance(obj,np.generic) else obj.tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--gait",type=Path,default=Path(__file__).resolve().parent/"runs/round2/gated/gait.json")
    p.add_argument("--vision",type=Path,default=DEFAULT_VISION)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--population",type=int,default=10)
    p.add_argument("--generations",type=int,default=2)
    p.add_argument("--train-pool",type=int,default=22)
    p.add_argument("--indoor-per-generation",type=int,default=6)
    p.add_argument("--val-seeds",type=int,default=4)
    p.add_argument("--train-start",type=int,default=12310000)
    p.add_argument("--val-start",type=int,default=13310000)
    p.add_argument("--search-seed",type=int,default=30187911)
    args=p.parse_args()
    if (args.workers<1 or args.generations<1 or args.population<4 or
            args.indoor_per_generation<2 or args.train_pool<args.indoor_per_generation or args.val_seeds<1):
        p.error("Need population>=4, train_pool>=indoor_per_generation>=2 and positive counts")
    if abs(args.train_start-args.val_start)<100000 or max(args.train_pool,args.val_seeds)>100000:
        p.error("Reserve distinct 100000-seed ranges for training and validation")
    args.out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(args.search_seed)
    train_seeds=(args.train_start+rng.choice(100000,args.train_pool,replace=False)).tolist()
    val_seeds=(args.val_start+rng.choice(100000,args.val_seeds,replace=False)).tolist()
    train_pool=[(c,s) for c in ("indoor","pedestrian") for s in train_seeds]
    validation=[(c,s) for c in CASES for s in val_seeds]
    report=dict(protocol="g1_navigation_v3",gait=str(args.gait),vision=str(args.vision),
                search_seed=args.search_seed,train_seeds=train_seeds,validation_seeds=val_seeds,
                controls="identical case, seed, actor and perception",generations=[])
    def save():
        tmp=args.out/"training.tmp"
        tmp.write_text(json.dumps(report,indent=2,default=serial,allow_nan=False),encoding="utf-8")
        tmp.replace(args.out/"training.json")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        archive=run_panel(pool,[None],train_pool,args.gait,args.vision)[0]
        report["training_archive"]=archive
        baseline={(r["kind"],r["seed"]):r for r in archive}
        previous=[NAV_INITIAL]
        candidates_to_select=[]
        width=.31*(NAV_HIGH-NAV_LOW)
        for gen in range(args.generations):
            tasks=teach_panel(archive,rng,args.indoor_per_generation)
            candidates=list(previous)
            while len(candidates)<args.population:
                parent=previous[int(rng.integers(len(previous)))]
                candidates.append(np.clip(parent+rng.normal(size=len(parent))*width,NAV_LOW,NAV_HIGH))
            by_candidate=run_panel(pool,candidates,tasks,args.gait,args.vision)
            ranked=sorted(range(len(candidates)),key=lambda i:accuracy_key(by_candidate[i]),reverse=True)
            elite=ranked[:2]
            previous=[candidates[i] for i in elite]
            candidates_to_select.append(previous[0].copy())
            width*=.57
            report["generations"].append(dict(tasks=tasks,paired_baseline=[baseline[t] for t in tasks],
                candidates=[dict(weights=c.tolist(),summary=stats(rows),rows=rows)
                            for c,rows in zip(candidates,by_candidate)],best=elite[0]))
            save()
            print("generation",gen+1,stats(by_candidate[elite[0]]),flush=True)
        candidates_to_select.extend(previous[1:])
        finalists=[None]+[np.array(w) for w in dict.fromkeys(tuple(w) for w in candidates_to_select)]
        trials=run_panel(pool,finalists,validation,args.gait,args.vision)
    val_summaries=[]
    for weights,rows in zip(finalists,trials):
        val_summaries.append(dict(weights=weights,summary=stats(rows),by_case=
            {c:stats([r for r in rows if r["kind"]==c]) for c in CASES},rows=rows))
    chosen=max((i for i,g in enumerate(trials) if preserves(g,trials[0])),key=lambda i:accuracy_key(trials[i]))
    params=finalists[chosen]
    artifact=dict(format="g1-navigation-v3",controller="baseline" if params is None else "range_feedback",
                  parameters={} if params is None else dict(zip(NAV_NAMES,params.tolist())))
    report.update(validation=val_summaries,selected=chosen,selected_artifact=artifact)
    save()
    (args.out/"navigator.json").write_text(json.dumps(artifact,indent=2),encoding="utf-8")
    print("selection",chosen,"baseline",stats(trials[0]),"selected",stats(trials[chosen]),flush=True)


if __name__=="__main__":
    main()
