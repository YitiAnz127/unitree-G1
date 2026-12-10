"""Rank already evaluated controllers on the predeclared third-round selection panel."""
import argparse
import json
from pathlib import Path
from statistics import mean


def summarize(folder, split="r3_selection"):
    panels = {}
    for panel in ("navigation", "rough", "transfer"):
        data = json.loads((folder / (panel + ".json")).read_text(encoding="utf8"))
        if data["split"] != split or data["panel"] != panel:
            raise ValueError(f"Unexpected split or panel in {folder}/{panel}.json")
        panels[panel] = data["rows"]
    nav, rough, transfer = (panels[p] for p in ("navigation","rough","transfer"))
    risk = sum(r["unsafe"] for r in nav) + sum(r["navigation"]["unsafe"] or r["fallen"] for r in transfer)
    missing = sum(not r["passed"] for r in nav) + sum(not r["task_passed"] for r in transfer)
    falls = sum(r["fallen"] for r in rough)
    passed = sum(r["passed"] for r in rough)
    speed_error = mean(r["forward_speed_mae_mps"] if r["forward_speed_mae_mps"] is not None else 1.0
                       for r in rough)
    return {"name":folder.name,"dangerous_navigation_or_transfer":risk,
            "navigation":[sum(r["passed"] for r in nav),len(nav)],
            "transfer":[sum(r["task_passed"] for r in transfer),len(transfer)],
            "rough":[passed,len(rough)],"rough_falls":falls,"rough_mean_speed_mae":speed_error,
            "rank":[risk,missing,falls,-passed,speed_error]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders",nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--split",choices=("r3_selection","r4_selection"),default="r3_selection")
    args=p.parse_args()
    ranked=sorted([summarize(f,args.split) for f in args.folders],key=lambda row:row["rank"])
    report={"split":args.split,"selected":ranked[0]["name"],"ranking":ranked}
    args.out.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report))


if __name__=="__main__":
    main()
