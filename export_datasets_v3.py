"""Export the Round 3 supervised training and validation arrays, without training.

From the G1 directory on the training host:
    python export_datasets_v3.py --round runs/round3 --out runs/round3/datasets --workers 6

Open each NPZ with numpy.load(path, allow_pickle=False). Inputs are x, labels y.
layout_offsets[i:i+2] delimit layout i in that shard. See manifest.json for
units, the original split RNG scheme, exact column order, checks and provenance.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import tempfile

import mujoco
import numpy as np


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def stage_shards(folder, prefix, x, y, groups, cap):
    """groups are (split-local index, terrain name, source layout seed or None, n)."""
    offsets=np.r_[0,np.asarray([g[3] for g in groups],np.int64).cumsum()]
    check(len(x)==len(y)==offsets[-1],f"{prefix} incomplete layout boundaries")
    check(x.dtype==np.float32 and np.isfinite(x).all() and np.isfinite(y).all(),f"{prefix} invalid samples")
    shards=[]
    def emit(first,end):
        start,stop = map(int,(offsets[first],offsets[end]))
        section=groups[first:end]
        arrays=dict(x=x[start:stop],y=y[start:stop],layout_offsets=offsets[first:end+1]-start,
                    layout_indices=np.asarray([g[0] for g in section],np.int32),
                    layout_terrain=np.asarray([g[1] for g in section],dtype="U16"))
        if section[0][2] is not None:
            arrays["layout_seeds"]=np.asarray([g[2] for g in section],np.int64)
        name=f"{prefix}-{len(shards):03d}.npz"
        path=folder/name
        np.savez_compressed(path,**arrays)
        if path.stat().st_size>cap:
            check(end-first>1,f"A single layout exceeds the {cap}-byte shard limit")
            middle=(first+end)//2
            emit(first,middle)
            emit(middle,end)
            return
        # Verify serialization within this export; original training arrays were not archived.
        with np.load(path,allow_pickle=False) as saved:
            for key,a in arrays.items():
                check(saved[key].dtype==a.dtype and np.array_equal(saved[key],a),f"Round-trip mismatch: {name}/{key}")
        shards.append(dict(file=name,bytes=path.stat().st_size,sha256=digest(path),rows=[start,stop],
                           layouts=[first,end]))
    emit(0,len(groups))
    return dict(rows=len(x),layouts=len(groups),features=list(x.shape[1:]),label_shape=list(y.shape[1:]),
                x_dtype=str(x.dtype),y_dtype=str(y.dtype),shards=shards)


def perception(folder, run, cap):
    from perception import HORIZONTAL_HEIGHTS,PROBE_DISTANCES,SECTOR_ANGLES,NOMINAL_CHEST
    from train_perception import TERRAINS,sample_data
    report_path=run/"perception/perception_metrics.json"
    log=json.loads(report_path.read_text(encoding="utf-8"))
    check(mujoco.__version__==log["mujoco_version"],"Use the training run's MuJoCo version")
    train_seed,valid_seed=int(log["train_seed"]),int(log["validation_seed"])
    check(train_seed!=valid_seed,"Perception seeds overlap")
    views=int(log["views_per_scene"])
    sectors=len(SECTOR_ANGLES)
    result=dict(source_report="perception/perception_metrics.json",source_report_sha256=digest(report_path),
                collector="train_perception.sample_data",x_columns=["horizontal_low_m","horizontal_high_m",
                "near_equivalent_vertical_m","middle_equivalent_vertical_m","far_equivalent_vertical_m"],
                y_columns=["obstacle_within_threshold","unsupported_or_drop"], y_values=[0,1],
                horizontal_heights_m=list(HORIZONTAL_HEIGHTS),downward_probe_distances_m=PROBE_DISTANCES.tolist(),
                nominal_chest_m=NOMINAL_CHEST,sector_angles_deg=np.rad2deg(SECTOR_ANGLES).tolist(),
                row_order="scene index, view index, sector index; sector varies fastest",
                rng="One NumPy generator per split. Layouts use successive draws, not independent layout seeds.",
                validation_count_source="Recorded validation_scenes * views_per_scene * sector_count",
                checks="Recorded split seeds, scene/view counts, training-sector total, generated per-layout terrain order, row counts and binary labels.")
    for split,seed,scenes in (("train",train_seed,int(log["train_scenes"])),
                              ("validation",valid_seed,int(log["validation_scenes"]))):
        check(scenes>0 and views>0,"Missing populated perception split")
        x,y,terrain=sample_data(seed,scenes,views)
        rows_per_scene=views*sectors
        groups=[(i,TERRAINS[i%len(TERRAINS)],None,rows_per_scene) for i in range(scenes)]
        check(x.shape==(scenes*rows_per_scene,5) and y.shape==(len(x),2),"Perception dimensions changed")
        check(np.isin(y,(0,1)).all(),"Perception labels must be exactly binary")
        expected=np.repeat([g[1] for g in groups],rows_per_scene)
        check(np.array_equal(expected,terrain),"Perception terrain order changed")
        if split=="train":
            check(len(x)==log["training_sectors"],"Mismatch with logged training-sector count")
        desc=stage_shards(folder,"perception-"+split,x,y.astype(np.uint8),groups,cap)
        desc.update(split_rng_seed=seed,views_per_layout=views,sectors_per_view=sectors,
                    views=scenes*views)
        result[split]=desc
    return result


def proprio(folder, run, cap, workers, base_override):
    from train_proprio_slope import FEATURES,collect
    report_path=run/"proprio/training.json"
    report=json.loads(report_path.read_text(encoding="utf-8"))
    metrics=report["estimator"]
    base=base_override or Path(report["base"])
    if not base.is_file() and base_override is None:
        base=Path(__file__).resolve().parent/"holosoma_baseline/fastsac_g1_29dof.onnx"
    check(base.is_file() and digest(base)==report["base_sha256"],"Source actor differs from the recorded collector actor")
    check(FEATURES.tolist()==report["features"],"Proprioceptor feature-column mismatch")
    episode_lists={k:report["supervised_"+k] for k in ("train","validation")}
    seeds=[int(r[0]) for rows in episode_lists.values() for r in rows]
    check(len(seeds)==len(set(seeds)),"Duplicate proprioceptive layout seed")
    result=dict(source_report="proprio/training.json",source_report_sha256=digest(report_path),
                source_actor=base.name,source_actor_sha256=report["base_sha256"],protocol=report["protocol"],
                collector="train_proprio_slope.collect",observation_indices=FEATURES.tolist(),
                x_columns="Unstandardized values selected from the 100-dimensional Holosoma actor input: body angular velocity, leg position offsets, leg velocities, projected gravity. The actor observation already applies Holosoma term scaling.",
                y="Signed cross-slope angle in the current body frame (radians), before target normalization.",
                row_order="Recorded layout order then sample time within the rollout; initial and invalid-support samples skipped by the original collector.",
                checks="Source actor hash, ordered seeds, terrain names and row counts for every episode, split totals and feature indices. Training feature mean/std and mean target, validation cross-slope row count.")
    with np.load(run/"proprio/slope_estimator.npz",allow_pickle=False) as stored:
        reference_mean,reference_std=stored["mean"],stored["std"]
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn")) as pool:
        for split,expected in episode_lists.items():
            tasks=[(int(s),k,base,report["protocol"]) for s,k,_ in expected]
            groups=[]
            states,labels=[],[]
            for i,(want,row) in enumerate(zip(expected,pool.map(collect,tasks))):
                seed,kind,x,y=row
                check([seed,kind,len(x)]==list(want),f"Logged layout mismatch: split={split}, want={want}, got={[seed,kind,len(x)]}")
                check(x.shape==(len(y),len(FEATURES)) and y.dtype==np.float32,"Invalid proprioceptor labels or shape")
                groups.append((i,kind,seed,len(x)));states.append(x);labels.append(y)
            x,y=np.concatenate(states),np.concatenate(labels)
            long_key="training" if split=="train" else "validation"
            check(len(groups)==metrics[long_key+"_episodes"] and len(x)==metrics[long_key+"_rows"],"Proprioceptive split totals differ from training log")
            if split=="train":
                mean,std=x.mean(0),np.maximum(x.std(0),.01)
                np.testing.assert_allclose(mean,reference_mean,rtol=2e-5,atol=2e-6)
                np.testing.assert_allclose(std,reference_std,rtol=2e-5,atol=2e-6)
                np.testing.assert_allclose(y.mean(),metrics["train_label_mean_rad"],rtol=2e-5,atol=2e-6)
                result["train_statistics_max_abs_error"]=dict(feature_mean=float(abs(mean-reference_mean).max()),
                    feature_std=float(abs(std-reference_std).max()),target_mean=float(abs(float(y.mean())-metrics["train_label_mean_rad"])))
            else:
                count=sum(g[3] for g in groups if g[1]=="cross_slope")
                check(count==metrics["validation_cross_slope_rows"],"Cross-slope validation count mismatch")
            result[split]=stage_shards(folder,"proprio-"+split,x,y,groups,cap)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--round",type=Path,default=Path("runs/round3"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--base",type=Path,help="Relocated original collection actor (verified by SHA-256)")
    p.add_argument("--max-file-mb",type=int,default=49)
    args=p.parse_args()
    if args.workers<1 or not 1<=args.max_file_mb<=50:
        p.error("Use positive workers and a shard cap of 1–50 decimal MB")
    dest=args.out.resolve()
    dest.parent.mkdir(parents=True,exist_ok=True)
    cap=args.max_file_mb*1000000
    with tempfile.TemporaryDirectory(prefix="g1_dataset_",dir=dest.parent) as tmp:
        folder=Path(tmp)
        meta=dict(format="g1-supervised-datasets-v3",numpy_version=np.__version__,mujoco_version=mujoco.__version__,
                  shard_limit_bytes=cap, layout_offsets="Half-open, local to each NPZ. Manifest row/layout ranges are half-open within the split.",
                  loading="np.load(path, allow_pickle=False); x and y are aligned along axis 0. Iterate shards in manifest order.",
                  provenance="Regenerated using recorded collection inputs and verified against logged counts/statistics. Original per-row arrays or checksums were not saved by training, so bitwise identity to original arrays was not tested.")
        meta["perception"]=perception(folder,args.round,cap)
        meta["proprio"]=proprio(folder,args.round,cap,args.workers,args.base)
        (folder/"manifest.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        dest.mkdir(parents=True,exist_ok=True)
        for path in sorted(folder.glob("*.npz")):
            path.replace(dest/path.name)
        (folder/"manifest.json").replace(dest/"manifest.json")
    for key in ("perception","proprio"):
        print(key,[(s,meta[key][s]["layouts"],meta[key][s]["rows"]) for s in ("train","validation")],flush=True)


if __name__=="__main__":
    main()
