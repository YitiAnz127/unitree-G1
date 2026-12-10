"""Aggregate whole-episode results without pooling development or extended terrain with the final panel."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from train_preview import rough_return


def load_rows(path):
    obj=json.loads(path.read_text(encoding="utf8"))
    return obj["rows"] if isinstance(obj,dict) else obj


def aggregate(rows):
    success=sum(r.get("passed",r.get("task_passed",False)) for r in rows)
    out={"n":len(rows),"passed":success,"falls":sum(r["fallen"] for r in rows)}
    if "max_lateral_error_m" in rows[0]:
        out["mean_rough_return"]=mean(rough_return(r) for r in rows)
        out["mean_max_lateral_error_m"]=mean(r["max_lateral_error_m"] for r in rows)
        speeds=[r["forward_speed_mae_mps"] for r in rows if r["forward_speed_mae_mps"] is not None]
        out["mean_defined_speed_mae_mps"]=mean(speeds) if speeds else None
        out["failed_checks"]=dict(Counter(k for r in rows for k,v in r["checks"].items() if not v))
    else:
        out["unsafe"]=sum(r.get("unsafe",r.get("navigation",{}).get("unsafe",False)) or r["fallen"] for r in rows)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit",type=Path,default=Path("runs/round4/audit"))
    a=p.parse_args()
    report={}
    for split in ("standard","extended"):
        result={}
        for path in sorted((a.audit/split).glob("*/*.json")):
            rows=load_rows(path)
            by_key="profile" if path.stem=="transfer" else "kind"
            result.setdefault(path.parent.name,{})[path.stem]={"total":aggregate(rows),"by_case":{
                k:aggregate([r for r in rows if r[by_key]==k]) for k in sorted(set(r[by_key] for r in rows))}}
        report[split]=result
        old=load_rows(a.audit/split/"round3/rough.json");new=load_rows(a.audit/split/"round4/rough.json")
        index=lambda rows:{(r["kind"],r["seed"]):r for r in rows}
        baseline,candidate=index(old),index(new)
        if baseline.keys()!=candidate.keys() or len(baseline)!=len(old) or len(candidate)!=len(new):
            raise ValueError("Paired terrain layout mismatch")
        labels={(True,True):"both_passed",(False,False):"both_failed",
                (False,True):"round4_only",(True,False):"round3_only"}
        report[split+"_paired_rough"]=dict(Counter(labels[(baseline[k]["passed"],candidate[k]["passed"])]
                                                        for k in baseline))
        report[split+"_paired_rough"]["mean_reward_change"]=mean(
            rough_return(candidate[k])-rough_return(baseline[k]) for k in baseline)
    regression={"first32":aggregate(load_rows(a.audit/"regression/first32.json"))}
    for path in sorted((a.audit/"regression").glob("*/*.json")):
        regression.setdefault(path.parent.name,{})[path.stem]=aggregate(load_rows(path))
    report["regression"]=regression
    (a.audit/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    for split in ("standard","extended"):
        for n,panels in report[split].items():
            print(split,n,{k:(v["total"]["passed"],v["total"]["n"],v["total"]["falls"])
                           for k,v in panels.items()})
        print(split,report[split+"_paired_rough"])
    print("regression",regression)


if __name__=="__main__":
    main()
