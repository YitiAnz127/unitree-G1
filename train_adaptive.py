"""Fit an eight-gain Holosoma feedback controller using return from physical rollouts.

Cross-entropy search uses common terrain seeds within each generation. Candidate
selection uses separate fixed validation terrain seeds. This script never reads
the formal evaluation panel or reports validation results as test performance.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from adaptive_gait import AdaptiveGait, HIGH, IDENTITY, INITIAL, LOW, NAMES, wrapped_simulator
from holosoma_baseline.g1_sim import POLICY_PATH
from policy_runtime import simulator_type
from rough_eval import CASES, run as run_rough


VALIDATION = (3000149,3000329,3000451)


def score(episode):
    def bounded_error(name,limit):
        measured = episode[name]
        return 2. if measured is None else min(float(measured)/limit,2.)

    return (2.8*episode["passed"] - 5.*episode["fallen"]
            + 1.3*min(max(episode["forward_distance_m"],0.)/3.6,1.)
            + .65*episode["checks"]["on_test_surface"]
            - .80*bounded_error("forward_speed_mae_mps",.17)
            - .70*bounded_error("max_lateral_error_m",.65)
            - .65*bounded_error("turn_error_rad",.18)
            - .65*bounded_error("stop_drift_m",.12))


def rollout(job):
    kind,seed,gait,gains = job
    result = run_rough((kind,seed,gait),sim_factory=wrapped_simulator(simulator_type(gait),gains))
    return kind,score(result),int(result["passed"]),int(result["fallen"])


def evaluate(pool, candidates, seeds, gait):
    jobs = [(k,s,gait,gains) for gains in candidates for k in CASES for s in seeds]
    outputs = list(pool.map(rollout,jobs))
    block = len(CASES)*len(seeds)
    summaries = []
    for i in range(len(candidates)):
        sample = outputs[i*block:(i+1)*block]
        means = [np.mean([value for case,value,_,_ in sample if case == k]) for k in CASES]
        summaries.append({"return":float(.75*np.mean(means)+.25*min(means)),
                          "passed":sum(row[2] for row in sample),"fallen":sum(row[3] for row in sample),
                          "n":block,"by_case":dict(zip(CASES,map(float,means)))})
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--gait",type=Path,default=POLICY_PATH)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--population",type=int,default=10)
    p.add_argument("--generations",type=int,default=5)
    p.add_argument("--train-seeds-per-generation",type=int,default=2)
    p.add_argument("--search-seed",type=int,default=92017)
    args = p.parse_args()
    if args.workers<1 or args.population<4 or args.generations<1 or not 1<=args.train_seeds_per_generation<=8:
        p.error("Require positive workers and generations, population >= 4 and 1-8 training seeds per generation")
    rng = np.random.default_rng(args.search_seed)
    args.out.mkdir(parents=True,exist_ok=True)
    report = {"weights_version":1,"algorithm":"Gaussian cross-entropy search",
              "gait":str(args.gait.resolve()),"gain_names":list(NAMES),"search_seed":args.search_seed,
              "population":args.population,"validation_seeds":list(VALIDATION),"history":[]}
    mean = INITIAL.copy()
    sigma = np.array([.095,.17,.15,.36,.32,.40,.13,.24])
    minimum_sigma = .018*(HIGH-LOW)
    best_return = -float("inf")

    def write_report():
        (args.out/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        controls = evaluate(pool,[IDENTITY,INITIAL],VALIDATION,args.gait)
        report["identity_validation"],report["fixed_initial_validation"] = controls
        write_report()
        print("Validation before search",controls,flush=True)
        for gen in range(args.generations):
            seeds = [2000101+gen*911+j*47 for j in range(args.train_seeds_per_generation)]
            # Include the previous mean and antithetic Gaussian samples from the CEM distribution.
            n_pairs = (args.population+1)//2
            noise = rng.standard_normal((n_pairs,len(mean)))
            perturbations = np.concatenate((noise,-noise))
            perturbations = perturbations[rng.permutation(len(perturbations))]
            candidates = np.clip(mean+sigma*perturbations[:args.population-1], LOW,HIGH)
            candidates = np.vstack((mean,candidates))
            summaries = evaluate(pool,candidates,seeds,args.gait)
            elite_count = max(2,args.population//4)
            order = sorted(range(len(candidates)),key=lambda j:summaries[j]["return"],reverse=True)
            elite = candidates[order[:elite_count]]
            proposed = .25*mean+.75*elite.mean(axis=0)
            sigma = np.maximum(minimum_sigma,.4*sigma+.6*elite.std(axis=0))
            # The updated distribution mean is learned. A winning sampled candidate is
            # also eligible; fixed or identity gains are recorded separately as controls.
            finalists = [proposed]
            best_sample = next(j for j in order if j!=0)
            if not np.array_equal(proposed,candidates[best_sample]):
                finalists.append(candidates[best_sample])
            val = evaluate(pool,finalists,VALIDATION,args.gait)
            idx = max(range(len(finalists)),key=lambda i:val[i]["return"])
            report["history"].append({"generation":gen+1,"train_seeds":seeds,
                                     "candidates":[{"gains":g.tolist(),**s}
                                                   for g,s in zip(candidates,summaries)],
                                     "validation":[{"gains":g.tolist(),**s} for g,s in zip(finalists,val)]})
            if val[idx]["return"] > best_return:
                best_return = val[idx]["return"]
                report["selected"] = {"generation":gen+1,"gains":finalists[idx].tolist(),**val[idx]}
                AdaptiveGait(finalists[idx]).save(args.out/"adaptive.npz")
            mean = proposed
            write_report()
            print(f"Generation {gen+1}/{args.generations}",report["selected"],flush=True)


if __name__ == "__main__":
    main()
