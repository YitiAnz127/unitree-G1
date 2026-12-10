"""Calibrate motion-feedback authority with paired MuJoCo walking, navigation and load trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from adaptive_gait import AdaptiveGait, GATE_NAMES
import evaluate
import rough_eval
import transfer_eval
from train_adaptive import score as rough_score
from unitree_baseline.g1_sim import _session


ROOT = Path(__file__).resolve().parent
# New calibration layouts shared by all candidates. Each panel has its own seeds.
SCREEN = {"navigation":(44711,), "rough":(45139,), "loaded":(46751,)}
VALID = {"navigation":(70117,73681,79187), "rough":(70901,74821,78259),
         "loaded":(71429,75331,79903)}
# floor, ceiling, attitude sensitivity, horizontal speed-error sensitivity, command-slew damping.
GATES = {
    "brake_only":(0.,0.,0.,0.,0.), "quarter":(.25,.25,0.,0.,0.),
    "half":(.5,.5,0.,0.,0.), "three_quarters":(.75,.75,0.,0.,0.),
    "full":(1.,1.,0.,0.,0.),
    "gentle":(.10,.8,4.,2.,4.), "broad":(.20,1.,7.,4.,3.),
    "posture":(.10,1.,11.,1.,5.), "tracking":(.10,1.,2.,6.,6.),
}


def save_recipe(folder, base, gate):
    folder.mkdir(parents=True,exist_ok=True)
    source,npz,actor,brake = base
    AdaptiveGait(npz.gains,gate).save(folder/"adaptive.npz")
    def reference(path):
        if folder.resolve().drive.lower() != path.drive.lower():
            return path.as_posix()
        return Path(os.path.relpath(path,folder)).as_posix()
    spec = dict(source, actor=reference(actor), braking=reference(brake),motion_feedback="adaptive.npz")
    for key in ("navigator","perception","terrain_preview"):
        if source.get(key) and Path(source[key]).is_absolute():
            spec[key]=reference(Path(source[key]))
    policy = folder/"gait.json"
    policy.write_text(json.dumps(spec,indent=2),encoding="utf-8")
    return policy


def read_source(path):
    path = path.resolve()
    spec = json.loads(path.read_text(encoding="utf-8"))
    for key in ("navigator","perception","terrain_preview"):
        if spec.get(key):
            spec[key]=str((path.parent/spec[key]).resolve(strict=True))
    if spec.get("format")!="g1-feedback-v1" or not spec.get("braking") or not spec.get("motion_feedback"):
        raise ValueError("Expected a G1 controller recipe with a gait, braking and motion feedback")
    actor = (path.parent/spec["actor"]).resolve(strict=True)
    brake = (path.parent/spec["braking"]).resolve(strict=True)
    feedback = AdaptiveGait.from_file(path.parent/spec["motion_feedback"])
    session = _session(actor)
    if session.get_inputs()[0].shape[-1]!=100 or session.get_outputs()[0].shape[-1]!=29:
        raise ValueError("Expected a 100-input, 29-action Holosoma actor")
    if feedback.gate is not None:
        raise ValueError("Calibrate from the previously trained ungated motion feedback")
    return spec,feedback,actor,brake


def episode(job):
    name,panel,case,seed,controller,vision = job
    torque_margin = None
    if panel=="rough":
        r = rough_eval.run((case,seed,controller))
        passed,fallen,unsafe,value = r["passed"],r["fallen"],r["fallen"],rough_score(r)
    else:
        if panel=="loaded":
            transfer = transfer_eval.run(("loaded_soft",case,seed,vision,controller))
            r = transfer["navigation"]
            fallen = transfer["fallen"]
            torque_margin = transfer["physics"]["fraction_substeps_all_requested_at_most_0p9"]
        else:
            r = evaluate.run_case(case,seed,controller,vision)
            fallen = r["fallen"]
        passed,unsafe = r["passed"] and not fallen, r["unsafe"] or fallen
        # Feature-specific tests (stopped before edge, yielded to person, etc.) come from
        # the existing acceptance protocol. Absolute goal distance is inappropriate for edge.
        value = float(np.mean(tuple(r["checks"].values())))
    return name,{"panel":panel,"case":case,"seed":seed,"passed":bool(passed),
                 "fallen":bool(fallen),"unsafe":bool(unsafe),"score":float(value),"torque_margin":torque_margin}


def summarize(rows):
    result = {}
    for panel in ("navigation","rough","loaded"):
        group = [r for r in rows if r["panel"]==panel]
        result[panel] = {"n":len(group),"passed":sum(r["passed"] for r in group),
                         "fallen":sum(r["fallen"] for r in group),"unsafe":sum(r["unsafe"] for r in group),
                         "score":float(np.mean([r["score"] for r in group]))}
    result["min_loaded_torque_margin"] = min(r["torque_margin"] for r in rows if r["panel"]=="loaded")
    return result


def ranking(s):
    nav,rough,load = (s[k] for k in ("navigation","rough","loaded"))
    guarded = (nav["unsafe"]+load["unsafe"] == 0 and
               nav["passed"]==nav["n"] and load["passed"]==load["n"])
    return (int(guarded),-nav["unsafe"]-load["unsafe"],nav["passed"]/nav["n"]+load["passed"]/load["n"],
            -rough["fallen"],rough["passed"]/rough["n"],rough["score"],
            nav["score"]+load["score"],s["min_loaded_torque_margin"])


def panel(pool, recipes, seeds, vision):
    cases = {"navigation":evaluate.CASES,"rough":rough_eval.CASES,"loaded":transfer_eval.CASES}
    jobs = [(name,key,case,seed,policy,vision) for name,policy in recipes.items()
            for key in cases for seed in seeds[key] for case in cases[key]]
    rows = {name:[] for name in recipes}
    for name,row in pool.map(episode,jobs):
        rows[name].append(row)
    result = {name:{"summary":summarize(items),"episodes":items} for name,items in rows.items()}
    order = sorted(result,key=lambda name:ranking(result[name]["summary"]),reverse=True)
    return result,order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=ROOT/"runs/round2/proprio_feedback.json")
    parser.add_argument("--vision",type=Path,default=evaluate.DEFAULT_VISION)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    if args.workers<1:
        parser.error("--workers must be positive")
    base = read_source(args.base)
    args.out.mkdir(parents=True,exist_ok=True)
    if ((args.out/"adaptive.npz").resolve() == (args.base.parent/base[0]["motion_feedback"]).resolve()
            or (args.out/"gait.json").resolve() == args.base.resolve()):
        parser.error("Output would replace a source controller artifact")
    report = {"method":"paired mixed-task gate calibration","base":str(args.base.resolve()),
              "gate_names":GATE_NAMES, "screen_seeds":SCREEN,"validation_seeds":VALID,
              "selection":"Guarded navigation and load success, then rough falls, rough passes and continuous tracking."}
    dst = args.out/"training.json"

    def checkpoint():
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        tmp.replace(dst)

    gates = dict(GATES)
    with tempfile.TemporaryDirectory(prefix="mixed_",dir=args.out) as tmp, ProcessPoolExecutor(max_workers=args.workers) as pool:
        recipes = {n:save_recipe(Path(tmp)/n,base,g) for n,g in gates.items()}
        screen,order = panel(pool,recipes,SCREEN,args.vision)
        print("Screen",[(n,ranking(screen[n]["summary"])[:6]) for n in order],flush=True)
        # Refine the best distinct gate shapes. Always retain both endpoint policies as controls.
        parents = order[:2]
        gates["refined"] = np.mean([gates[n] for n in parents],axis=0).tolist()
        recipes["refined"] = save_recipe(Path(tmp)/"refined",base,gates["refined"])
        finalists = list(dict.fromkeys([*order[:3],"refined","brake_only","full"]))
        report.update(gates=gates,refinement_parents=parents,screen=screen,finalists=finalists)
        checkpoint()
        valid,order = panel(pool,{n:recipes[n] for n in finalists},VALID,args.vision)
        chosen = order[0]
        save_recipe(args.out,base,gates[chosen])
        report.update(validation=valid,selected=chosen,validation_order=order)
        checkpoint()
        print("Selected",chosen,valid[chosen]["summary"],flush=True)


if __name__ == "__main__":
    main()
