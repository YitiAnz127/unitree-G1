"""Run matched navigation, terrain and dynamics panels for a frozen gait."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import evaluate
import rough_eval
import transfer_eval


SEEDS = {
    "development": {"navigation": (751107, 751219, 751331), "rough": (752103, 752211, 752311),
                    "transfer": (753109, 753229)},
    "holdout": {"navigation": (9611007, 9611081, 9611213, 9611459, 9611551, 9611703),
                "rough": (9620021, 9620147, 9620311, 9620453, 9620579, 9620697, 9620833, 9620941),
                "transfer": (9630007, 9630157, 9630319, 9630431)},
    "confirmation": {"navigation": (9712001,9712097,9712243,9712399,9712559,9712691,9712813,9712951),
                     "rough": (9721003,9721117,9721273,9721451,9721567,9721679,9721783,9721891,
                               9721933,9722137,9722279,9722383),
                     "transfer": (9731011,9731153,9731297,9731483)},
    "r3_selection": {"navigation": (31910201,31910273,31910457,31910631,31910883),
                     "rough": (31921013,31921137,31921281,31921429,31921663,31921733,31921849,31921967),
                     "transfer": (31931043,31931279,31931587)},
    "r3_final": {"navigation": (39410027,39410153,39410281,39410389,39410523,39410713,
                                39410831,39410979,39411107,39411259,39411381,39411513),
                 "rough": (39421003,39421157,39421291,39421423,39421583,39421711,
                           39421839,39421987,39422131,39422269,39422397,39422523,
                           39422681,39422819,39422977,39423093,39423221,39423373),
                 "transfer": (39431011,39431177,39431329,39431503,39431637,39431799)},
    "r4_selection": {"navigation": (62101039,62101129,62101247,62101417,62101583,62101709),
                     "rough": (62201021,62201151,62201297,62201407,62201579,62201717,62201853,
                               62201947,62202071,62202213,62202337,62202463),
                     "transfer": (62301089,62301239,62301493)},
    "r4_final": {"navigation": (74100043,74100199,74100311,74100473,74100569,74100727,
                                74100889,74101033,74101199,74101333,74101477,74101619,
                                74101781,74101903,74102059,74102197),
                 "rough": (74200039,74200197,74200323,74200487,74200649,74200789,
                           74200943,74201093,74201221,74201389,74201529,74201671,
                           74201813,74201969,74202107,74202263,74202407,74202557,
                           74202703,74202859,74203013,74203153,74203313,74203451),
                 "transfer": (74300053,74300213,74300381,74300527,74300689,74300833,74301019,74301157)},
    "r4_extended": {"rough": (74500021,74500213,74500493,74500627,74500823,74501077,
                              74501257,74501471,74501657,74501861,74502071,74502299,
                              74502519,74502701,74502943,74503119)}
}


def episode(job):
    panel, kind, seed, profile, gait, *variant = job
    if panel == "rough":
        return rough_eval.run((kind, seed, gait),extended=bool(variant and variant[0]))
    if panel == "transfer":
        return transfer_eval.run((profile, kind, seed, None, gait))
    row = evaluate.run_case(kind, seed, gait, None)
    row.pop("trace")
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", required=True, choices=SEEDS)
    p.add_argument("--panels", nargs="+", choices=("navigation","rough","transfer"),
                   default=("navigation","rough","transfer"))
    p.add_argument("--gait", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
    if args.split=="r4_extended" and list(args.panels)!=["rough"]:
        p.error("The extended terrain test uses --panels rough")
    args.out.mkdir(parents=True, exist_ok=True)
    cases = {"navigation":evaluate.CASES,"rough":rough_eval.CASES,"transfer":transfer_eval.CASES}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for panel in args.panels:
            dst = args.out / (panel + ".json")
            if dst.exists():
                raise FileExistsError(dst)
            profiles = transfer_eval.PROFILES if panel == "transfer" else (None,)
            jobs = [(panel,k,s,profile,args.gait,args.split=="r4_extended") for profile in profiles for k in cases[panel]
                    for s in SEEDS[args.split][panel]]
            rows = list(pool.map(episode,jobs))
            report = {"policy":str(args.gait),"split":args.split,"panel":panel,"rows":rows}
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False,
                                      default=lambda x:x.item()), encoding="utf8")
            tmp.replace(dst)
            print(panel,sum(r.get("passed",r.get("task_passed",False)) for r in rows),"/",len(rows),
                  "falls",sum(r["fallen"] for r in rows), flush=True)


if __name__ == "__main__":
    main()
