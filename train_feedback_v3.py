"""Multitask cross-entropy search for a Holosoma velocity-feedback policy.

Every generation changes its paired training layouts. Rough performance screens
the population; real navigation and loaded stopping constrain its elites. The
same separate validation set scores the initial policy and each generation's
winner. Deployment uses an ordinary 100->29 actor plus v2 feedback and brake.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np

from adaptive_gait import AdaptiveGait, GATE_NAMES, HIGH, LOW, NAMES
import evaluate
import rough_eval
import transfer_eval
from train_adaptive import score as rough_score
from train_mixed import episode, save_recipe
from unitree_baseline.g1_sim import _session


ROOT = Path(__file__).resolve().parent
KEYS = (*NAMES,*GATE_NAMES)
LOWER = np.r_[LOW,0.,.30,0.,0.,0.]
UPPER = np.r_[HIGH,.80,1.,16.,10.,16.]
STD = np.array([.065,.10,.095,.24,.22,.32,.10,.16,.12,.14,2.7,1.7,3.2])
VALID = {"rough":(42031007,42031039,42031117,42031181,42031237,42031319),
         "navigation":(42110123,42110189,42110239),"loaded":(42221013,42221119,42221163)}
TASKS = {"rough":rough_eval.CASES,"navigation":evaluate.CASES,"loaded":transfer_eval.CASES}


def constrain(points):
    p = np.clip(np.asarray(points,dtype=float),LOWER,UPPER).copy()
    p[...,8] = np.minimum(p[...,8],p[...,9])
    return p


def start(args):
    base = args.base.resolve(strict=True)
    spec = json.loads(base.read_text(encoding="utf8"))
    for key in ("navigator","perception","terrain_preview"):
        if spec.get(key):
            spec[key] = str((base.parent/spec[key]).resolve(strict=True))
    if spec.get("format") != "g1-feedback-v1" or not spec.get("braking") or not spec.get("motion_feedback"):
        raise ValueError("Base must contain a 100->29 actor, brake and gait feedback")
    actor = (args.actor or base.parent/spec["actor"]).resolve(strict=True)
    brake = (base.parent/spec["braking"]).resolve(strict=True)
    feedback = AdaptiveGait.from_file((args.init_feedback or base.parent/spec["motion_feedback"]))
    if feedback.gate is None:
        raise ValueError("Expected a v2 gated feedback initialization")
    session = _session(actor)
    if len(session.get_inputs())!=1 or session.get_inputs()[0].shape[-1]!=100 or session.get_outputs()[0].shape[-1]!=29:
        raise ValueError("Actor must accept 100 observations and emit 29 joint actions")
    vector = np.r_[feedback.gains,feedback.gate]
    if not np.array_equal(vector,constrain(vector)):
        raise ValueError("Base feedback falls outside this search's physical range")
    if (args.out/"adaptive.npz").resolve() == (base.parent/spec["motion_feedback"]).resolve():
        raise ValueError("Use a separate output directory from the starting policy")
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/"training.json").exists():
        raise FileExistsError(f"Existing feedback run at {args.out}; choose a new --out")
    # One immutable actor/brake snapshot serves every candidate, including concurrent GPU runs.
    frozen_actor,frozen_brake = args.out/"actor.onnx",args.out/"braking.json"
    shutil.copyfile(actor,frozen_actor)
    shutil.copyfile(brake,frozen_brake)
    return (spec,frozen_actor.resolve(),frozen_brake.resolve()), vector


def recipe(folder, frozen, vector):
    spec,actor,brake = frozen
    return save_recipe(folder,(spec,AdaptiveGait(vector[:8]),actor,brake),vector[8:])


def collect(pool, policies, seeds, vision):
    work = [(name,panel,case,s,path,vision) for name,path in policies.items()
            for panel,values in seeds.items() for case in TASKS[panel]
            for s in (values[case] if isinstance(values,dict) else values)]
    rows = {name:[] for name in policies}
    for name,row in pool.map(episode,work):
        rows[name].append(row)
    return rows


def mining_probe(job):
    role,case,seed,policy = job
    trial = rough_eval.run((case,seed,policy))
    return role,case,seed,{"reward":rough_score(trial), **{key:trial[key] for key in
                           ("passed","fallen","duration_s","checks","forward_distance_m",
                            "max_lateral_error_m","forward_speed_mae_mps","turn_error_rad","stop_drift_m")}}


def select_layouts(rows, count, rng, parity):
    """Reserve independent uniform draws before looking at either policy's outcome."""
    n_random = math.ceil(count/3)
    selected = {int(i):"uniform_random" for i in rng.choice(len(rows),n_random,replace=False)}

    def priority(i, bucket):
        prior,teacher = rows[i]["incumbent"],rows[i]["rpl"]
        gap = teacher["reward"]-prior["reward"]
        if bucket=="teacher_advantage":
            return (int(teacher["passed"] and not prior["passed"]),int(not prior["passed"]),gap)
        if bucket=="both_difficult":
            return (int(prior["fallen"] and teacher["fallen"]),-max(prior["reward"],teacher["reward"]))
        return (int(prior["fallen"]),int(not prior["passed"]),-prior["reward"])

    for slot in range(count-n_random):
        remaining = [i for i in range(len(rows)) if i not in selected]
        # When possible retain an incumbent success among the selected scenarios as well.
        successful = [i for i in remaining if rows[i]["incumbent"]["passed"]]
        if slot==count-n_random-1 and successful and not any(rows[i]["incumbent"]["passed"] for i in selected):
            selected[int(rng.choice(successful))] = "retained_incumbent_success"
            continue
        buckets = ("teacher_advantage","both_difficult") if (slot+parity)%2==0 else ("both_difficult","teacher_advantage")
        for bucket in (*buckets,"incumbent_difficulty"):
            options = remaining
            if bucket=="teacher_advantage":
                options = [i for i in remaining if (rows[i]["rpl"]["passed"] and not rows[i]["incumbent"]["passed"])
                           or rows[i]["rpl"]["reward"]-rows[i]["incumbent"]["reward"]>.35]
            elif bucket=="both_difficult":
                options = [i for i in remaining if not rows[i]["rpl"]["passed"] and not rows[i]["incumbent"]["passed"]]
            if options:
                selected[max(options,key=lambda i:priority(i,bucket))]=bucket
                break
    for i,row in enumerate(rows):
        row["selected"] = i in selected
        row["reason"] = selected.get(i,"not_selected")
        row["reward_gap_rpl_minus_incumbent"] = row["rpl"]["reward"]-row["incumbent"]["reward"]
    return [rows[i]["seed"] for i in selected]


def mine(pool,args,generation,incumbent,incumbent_info):
    pool_seeds = {case:[args.layout_offset + 51100007 + 3539*generation + 400009*i + 113*j for j in range(args.mine_pool)]
                  for i,case in enumerate(rough_eval.CASES)}
    jobs = [(role,case,s,path) for case,seeds in pool_seeds.items() for s in seeds
            for role,path in (("incumbent",incumbent),("rpl",args.teacher))]
    outcomes = {(role,case,s):value for role,case,s,value in pool.map(mining_probe,jobs)}
    layouts,selected = [],{}
    for i,(case,seeds) in enumerate(pool_seeds.items()):
        group = []
        for seed in seeds:
            xml,z0,_,geometry,friction = rough_eval.surface(case,seed)
            group.append({"case":case,"seed":seed,"geometry":geometry,"friction":friction,
                          "reset_height_offset":z0,"worldbody_xml":xml,
                          **{role:outcomes[(role,case,seed)] for role in ("incumbent","rpl")}})
        random = np.random.default_rng(np.random.SeedSequence((args.search_seed,generation,i,6907)))
        selected[case] = select_layouts(group,args.rough_seeds,random,generation+i)
        layouts.extend(group)
    folder=args.out/"curriculum"
    folder.mkdir(exist_ok=True)
    write_json(folder/f"generation_{generation:03d}.json",{
        "generation":generation,"incumbent":incumbent_info,"terrain_generator":"rough_eval.surface",
        "protocol":"g1_blind_rough_v1 (RPL uses its native depth input)",
        "uniform_draws_per_terrain":math.ceil(args.rough_seeds/3),
        "selected_seeds":selected,"layouts":layouts})
    print(f"Mined generation {generation}: selected {sum(map(len,selected.values()))}/{len(layouts)} layouts",flush=True)
    return selected


def metrics(rows):
    panels = {}
    for panel in dict.fromkeys(r["panel"] for r in rows):
        sample = [r for r in rows if r["panel"]==panel]
        if panel == "rough":
            each = [np.mean([r["score"] for r in sample if r["case"]==k]) for k in TASKS[panel]]
            value = (.80*np.mean(each)+.20*min(each))/4
        else:
            value = np.mean([2*r["passed"]-1+.2*r["score"]-2*r["unsafe"]-2*r["fallen"] for r in sample])
        panels[panel] = {"n":len(sample),"passed":sum(r["passed"] for r in sample),
                         "falls":sum(r["fallen"] for r in sample),"unsafe":sum(r["unsafe"] for r in sample),
                         "return":float(value)}
    weights = {"rough":.60,"navigation":.25,"loaded":.15}
    reward = sum(weights[k]*v["return"] for k,v in panels.items())/sum(weights[k] for k in panels)
    return {"return":float(reward),"n":len(rows),"passed":sum(r["passed"] for r in rows),
            "falls":sum(r["fallen"] for r in rows),"panels":panels}


def guard_rank(result):
    guard = [result["panels"][k] for k in ("navigation","loaded")]
    fail = sum(x["n"]-x["passed"] for x in guard)
    unsafe = sum(x["unsafe"] for x in guard)
    rough = result["panels"]["rough"]
    return (int(not unsafe and not fail),-unsafe,-fail,-rough["falls"],rough["passed"],result["return"])


def write_json(dst,data):
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(dst)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=ROOT/"runs/round2/gated/gait.json")
    p.add_argument("--actor",type=Path,help="Optional compatible 100->29 actor ONNX")
    p.add_argument("--init-feedback",type=Path,help="Optional feedback from a previous actor pilot")
    p.add_argument("--vision",type=Path,default=evaluate.DEFAULT_VISION)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--generations",type=int,default=10)
    p.add_argument("--population",type=int,default=10)
    p.add_argument("--rough-seeds",type=int,default=3,help="Fresh seeds per rough case and generation")
    p.add_argument("--shortlist",type=int,default=3)
    p.add_argument("--search-seed",type=int,default=34179)
    p.add_argument("--hard-mine",action="store_true",help="Use paired physical trials of the incumbent and RPL to sample rough layouts")
    p.add_argument("--teacher",type=Path,help="Published RPL depth-student ONNX for paired terrain scoring")
    p.add_argument("--mine-pool",type=int,default=6,help="Fresh layouts per terrain before selection")
    p.add_argument("--layout-offset",type=int,default=0,help="Use an independent set of training and validation layouts")
    p.add_argument("--spread-scale",type=float,default=1.0,help="Initial search radius relative to the original search")
    p.add_argument("--anchor-best",action="store_true",help="Compare the validated incumbent on each new training batch")
    args=p.parse_args()
    if not (args.workers>=1 and args.generations>=1 and 2<=args.shortlist<args.population
            and 1<=args.rough_seeds<=12):
        p.error("Require workers/generations >= 1, 2 <= shortlist < population, and 1-12 rough seeds")
    if args.hard_mine != (args.teacher is not None):
        p.error("Pass --hard-mine and --teacher together")
    if args.hard_mine:
        if not args.rough_seeds<=args.mine_pool<=24:
            p.error("--mine-pool must cover --rough-seeds and be <= 24")
        args.teacher = args.teacher.resolve(strict=True)
        if [v.name for v in _session(args.teacher).get_inputs()] != ["actor_obs_lower_body","actor_obs_upper_body"]:
            p.error("--teacher must be the RPL depth-student ONNX")
    frozen,initial = start(args)
    if not 0 < args.spread_scale <= 2:
        p.error("spread-scale must be in (0,2]")
    valid_seeds={k:tuple(s+args.layout_offset for s in seeds) for k,seeds in VALID.items()}
    rng = np.random.default_rng(args.search_seed)
    mean,sigma = initial.copy(),STD.copy()*args.spread_scale
    history = []
    report = {"algorithm":"guarded cross-entropy search on paired physical rollouts",
              "initial_recipe":str(args.base.resolve()),"actor_source":str(args.actor.resolve()) if args.actor else None,
              "initial_feedback":str(args.init_feedback.resolve()) if args.init_feedback else None,
              "parameter_names":KEYS,"search_seed":args.search_seed,"validation_seeds":valid_seeds,
              "layout_offset":args.layout_offset,"spread_scale":args.spread_scale,"anchor_best":args.anchor_best,
              "population":args.population,"shortlist":args.shortlist,"rough_seeds_per_case":args.rough_seeds,
              "generations":args.generations,"history":history,
              "selection":"Navigation and loaded trials: zero hazards and completion first. Then rough falls, passes and mixed return."}
    if args.hard_mine:
        report["curriculum"]={"method":"RPL/previous-controller paired terrain selection",
                              "teacher":str(args.teacher),"teacher_sha256":hashlib.sha256(args.teacher.read_bytes()).hexdigest(),
                              "teacher_source":"https://github.com/amazon-far/RPL/tree/1ca0250ba3745381cfbfb2b72ebcf55e995076da",
                              "pool_per_terrain":args.mine_pool,"selected_per_terrain":args.rough_seeds,
                              "records":"curriculum/generation_*.json","uniform_minimum":math.ceil(args.rough_seeds/3)}
    with tempfile.TemporaryDirectory(prefix="search_",dir=args.out) as tmp, ProcessPoolExecutor(max_workers=args.workers) as pool:
        work = Path(tmp)
        initial_path = recipe(work/"initial",frozen,initial)
        initial_rows = collect(pool,{"initial":initial_path},valid_seeds,args.vision)["initial"]
        selected = metrics(initial_rows)
        best = initial.copy()
        report["initial_validation"] = selected
        report["selected"] = {"generation":0,"parameters":best.tolist(),"validation":selected}
        recipe(args.out,frozen,best)
        write_json(args.out/"best_validation.json",initial_rows)
        write_json(args.out/"training.json",report)
        print("Initial validation",selected,flush=True)
        for gen in range(1,args.generations+1):
            seeds = {"rough":tuple(41100007 + 2117*gen+97*j for j in range(args.rough_seeds)),
                     "navigation":(41220037+2017*gen,), "loaded":(41330047+2081*gen,)}
            seeds={k:tuple(s+args.layout_offset for s in vals) for k,vals in seeds.items()}
            if args.hard_mine:
                # Start with the previous round's frozen recipe. Later rounds probe the
                # validated incumbent on this run's actor before changing any candidate.
                previous = args.base.resolve() if gen==1 else args.out/"gait.json"
                details = ({"source":"previous_round","recipe":str(previous)} if gen==1 else
                           {"source":"current_run_incumbent","validated_generation":report["selected"]["generation"],
                            "actor":"../actor.onnx","braking":"../braking.json","parameters":best.tolist()})
                seeds["rough"] = mine(pool,args,gen,previous,details)
            # All agents see the same seeds in one generation. Half the proposals are
            # mirrored to reduce variation in the estimated promising directions.
            noise = rng.normal(size=((args.population-1+1)//2,len(mean)))
            directions = np.stack((noise,-noise),axis=1).reshape(-1,len(mean))[:args.population-1]
            candidates = np.vstack((mean,constrain(mean+sigma*directions)))
            if args.anchor_best:
                candidates[1]=best
            vectors = {f"p{i}":x for i,x in enumerate(candidates)}
            policies = {k:recipe(work/k,frozen,v) for k,v in vectors.items()}
            rough = collect(pool,policies,{"rough":seeds["rough"]},args.vision)
            rough_metrics = {k:metrics(rows) for k,rows in rough.items()}
            ranked = sorted(vectors,key=lambda k:rough_metrics[k]["return"],reverse=True)
            # Guard the current mean too when rough screening does not retain it.
            short = list(dict.fromkeys([*ranked[:args.shortlist],"p0"]+(["p1"] if args.anchor_best else [])))
            guards = collect(pool,{k:policies[k] for k in short},
                             {k:seeds[k] for k in ("navigation","loaded")},args.vision)
            mixed = {k:metrics(rough[k]+guards[k]) for k in short}
            ordered = sorted(short,key=lambda k:guard_rank(mixed[k]),reverse=True)
            winner = ordered[0]
            val_rows = collect(pool,{winner:policies[winner]},valid_seeds,args.vision)[winner]
            val = metrics(val_rows)
            if guard_rank(val)>guard_rank(selected):
                best,selected = vectors[winner].copy(),val
                report["selected"] = {"generation":gen,"parameters":best.tolist(),"validation":selected}
                recipe(args.out,frozen,best)
                write_json(args.out/"best_validation.json",val_rows)
            elites = np.array([vectors[k] for k in ordered[:min(3,len(ordered))]])
            mean = constrain(.25*mean+.75*np.average(elites,axis=0,weights=np.arange(len(elites),0,-1)))
            sigma = np.maximum(.025*(UPPER-LOWER),.65*sigma+.35*elites.std(axis=0))
            population_returns = [r["return"] for r in rough_metrics.values()]
            mixed_returns = [r["return"] for r in mixed.values()]
            summary = {"generation":gen,"training_seeds":seeds,
                       "population_rough_mean_return":float(np.mean(population_returns)),
                       "population_rough_best_return":float(max(population_returns)),
                       "training_mean_return":float(np.mean(mixed_returns)),
                       "training_best_return":float(max(mixed_returns)),
                       "training_winner":winner,"training_winner_metrics":mixed[winner],
                       "validation_return":val["return"],"validation_passed":val["passed"],"validation_falls":val["falls"],
                       "validation":val,"selected_generation":report["selected"]["generation"],
                       "candidates":{k:{"parameters":v.tolist(),"rough":rough_metrics[k],"mixed":mixed.get(k)}
                                     for k,v in vectors.items()}}
            history.append(summary)
            write_json(args.out/"training.json",report)
            print(f"Gen {gen}/{args.generations} mixed mean/best {summary['training_mean_return']:.3f}/"
                  f"{summary['training_best_return']:.3f} | validation {val['return']:.3f} "
                  f"{val['passed']}/{val['n']} falls {val['falls']} | selected {report['selected']['generation']}",flush=True)
    report["completed"] = True
    write_json(args.out/"training.json",report)


if __name__=="__main__":
    main()
