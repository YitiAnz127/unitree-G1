"""Fit a body-frame cross-slope estimator, fold it into a 100-to-29 Holosoma policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import onnx
from onnx import helper, numpy_helper

from holosoma_baseline.g1_sim import G1Sim
from rough_eval import run as rough_run, surface
from unitree_baseline.g1_sim import _session

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "runs/command01/gait.onnx"
# Scaled body angular velocity, 12 relative leg positions, 12 leg velocities, gravity.
FEATURES = np.r_[29:32, 37:49, 66:78, 95:98].astype(np.int64)
KINDS = ("cross_slope", "flat", "cross_slope", "gravel", "cross_slope", "stairs")
EXPANDED_KINDS = ("cross_slope","flat","cross_slope","gravel","cross_slope","stairs",
                  "cross_slope","incline","cross_slope","gravel","cross_slope","stairs")
ANGLE_LIMIT = .17
DEADBAND = .042


def expanded_surface(kind,seed,rng):
    if kind in ("gravel","stairs"):
        xml,z0,_,_,_ = surface(kind,seed)
        return xml,z0,0.,0.
    # Use one rectangular plane for both transverse and longitudinal bank. Its top
    # runs through (2, 0, z_mid); g=(gx,gy) is the true horizontal height gradient.
    signed_angle = rng.choice((-1.,1.)) * rng.uniform(2.,9.) if kind!="flat" else 0.
    phi = math.radians(signed_angle)
    along_x = kind=="incline"
    gx,gy = (math.tan(phi),0.) if along_x else (0.,math.tan(phi))
    zmid = .44 if along_x else .30
    normal = np.array([-gx,-gy,1.]); normal /= np.linalg.norm(normal)
    thickness=.05
    origin=np.array([2.,0.,zmid]) - thickness*normal
    qy=-math.sin(phi/2) if along_x else 0.
    qx=0. if along_x else math.sin(phi/2)
    values=lambda a:" ".join(f"{v:.10g}" for v in a)
    geom=ET.Element("geom",type="box",size="4 1.65 .05",pos=values(origin),
                    quat=values((math.cos(phi/2),qx,qy,0.)),
                    friction=f"{rng.uniform(.68,1.08):.7f} .01 .001",priority="1")
    return ET.tostring(geom,encoding="unicode"),zmid-2*gx,gx,gy


def expanded_commands(rng):
    sign = rng.choice([-1.,1.])
    # Every episode includes translating, turning and stopping. Shuffle the middle
    # stages to expose state transitions with different approach speeds and directions.
    middle = [(int(rng.integers(50,96)), (rng.uniform(.12,.48),sign*rng.uniform(.04,.22),sign*rng.uniform(.1,.36))),
              (int(rng.integers(48,77)), (0.,0.,-sign*rng.uniform(.11,.35))),
              (int(rng.integers(55,90)), (-rng.uniform(.1,.33),-sign*rng.uniform(.01,.17),rng.uniform(-.18,.18)))]
    rng.shuffle(middle)
    return ([(int(rng.integers(16,42)),(0.,0.,0.)),
             (int(rng.integers(84,142)),(rng.uniform(.25,.65),rng.uniform(-.09,.09),rng.uniform(-.18,.18)))]
            + middle + [(int(rng.integers(40,67)),(0.,0.,0.))])


def collect(task):
    seed, kind, base, *options = task
    expanded = bool(options and options[0]=="expanded")
    rng = np.random.default_rng(seed)
    if expanded:
        xml,z0,gx,gy=expanded_surface(kind,seed,rng)
    elif kind == "flat":
        xml, z0, slope = "", 0., 0.
    else:
        xml,z0,_,geometry,_ = surface(kind,seed)
        slope = math.radians(geometry.get("slope_deg",0.))
    if Path(base).suffix == ".json":
        from policy_runtime import simulator_type
        sim = simulator_type(base)(terrain_xml=xml, policy_path=base)
    else:
        sim = G1Sim(xml,base)
    if expanded:
        start_yaw = rng.uniform(-.65,.65)
        x0,y0 = rng.uniform(-.22,.10),rng.uniform(-.20,.20)
        sim.reset(yaw=start_yaw,xy=(x0,y0),z_offset=z0+gx*x0+gy*y0)
        sim.data.qvel[:2] = rng.uniform(-.07,.07,2)
        sim.data.qvel[5] = rng.uniform(-.10,.10)
        mujoco.mj_forward(sim.model,sim.data)
    else:
        gx,gy=0.,math.tan(slope)
        sim.reset(yaw=rng.uniform(-.45,.45),z_offset=z0)
    sign = rng.choice([-1.,1.])
    commands = [(35, (0.,0.,0.)),
                (120,(rng.uniform(.32,.62),rng.uniform(-.1,.1),rng.uniform(-.12,.12))),
                (75,(rng.uniform(.18,.43),.12*sign,.25*sign)),
                (50,(0.,0.,-.25*sign)),
                (80,(-.22,-.08*sign,.12*sign)), (65,(0.,0.,0.))]
    if expanded:
        commands=expanded_commands(rng)
    states, labels = [], []
    index = 0
    for duration,cmd in commands:
        for _ in range(duration):
            # The observation is formed at the start of step(); label the same instant.
            yaw = sim.yaw()
            x,y = sim.data.qpos[:2].copy()
            sim.step(cmd)
            if sim.fallen():
                return seed,kind,np.asarray(states,np.float32).reshape(-1,len(FEATURES)),np.asarray(labels,np.float32)
            if index >= 15 and index % 3 == 0:
                if (not gx and not gy) or (-1.7 < x < 5.7 and abs(y) < (1.47 if expanded else 1.08)
                                          and z0+gx*x+gy*y>.045):
                    states.append(sim.last_observation[FEATURES].copy())
                    labels.append(math.atan(gy*math.cos(yaw)-gx*math.sin(yaw)))
            index += 1
    return seed,kind,np.asarray(states,np.float32).reshape(-1,len(FEATURES)),np.asarray(labels,np.float32)


def fit(train,valid,device,epochs,log_path=None,batch_size=512,expanded=False,
        warm_start=None,learning_rate=.002,cosine=False):
    import torch
    from torch import nn
    torch.manual_seed(10987)
    torch.set_num_threads(1)
    x = np.concatenate([r[2] for r in train])
    y = np.concatenate([r[3] for r in train])
    mean = x.mean(0)
    std = np.maximum(x.std(0), .01)
    def tensors(rows):
        xx = np.concatenate([r[2] for r in rows])
        yy = np.concatenate([r[3] for r in rows])
        return (torch.from_numpy((xx-mean)/std).to(device),
                torch.from_numpy(yy[:,None]/ANGLE_LIMIT).to(device))
    tx,ty = tensors(train)
    vx,vy = tensors(valid)
    cross_mask=torch.from_numpy(np.concatenate([np.repeat(r[1]=="cross_slope",len(r[3]))
                                                 for r in valid])).to(device)
    if not cross_mask.any():
        raise ValueError("Validation split must include physical cross-slope observations")
    hidden=(48,24) if expanded else (32,16)
    model = nn.Sequential(nn.Linear(len(FEATURES),hidden[0]),nn.Tanh(),
                          nn.Linear(*hidden),nn.Tanh(),nn.Linear(hidden[1],1),nn.Tanh()).to(device)
    if warm_start:
        # Express the previous network in the new split's normalization coordinates.
        with np.load(warm_start, allow_pickle=False) as old, torch.no_grad():
            if not np.array_equal(old["features"], FEATURES):
                raise ValueError("Warm-start feature order mismatch")
            for i,layer in enumerate((model[0],model[2],model[4])):
                w,b=old[f"w{i}"],old[f"b{i}"]
                if i==0:
                    b=b+((mean-old["mean"])/old["std"])@w
                    w=(std/old["std"])[:,None]*w
                layer.weight.copy_(torch.as_tensor(w.T,device=device))
                layer.bias.copy_(torch.as_tensor(b,device=device))
    opt = torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=1.e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=learning_rate*.045) if cosine else None
    best, best_epoch, best_score, history = None, 0, math.inf, []
    for epoch in range(0 if warm_start else 1,epochs+1):
        model.train()
        for ids in (torch.randperm(len(tx),device=device).split(batch_size) if epoch else ()):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(model(tx[ids]),ty[ids],beta=.18)
            loss.backward()
            opt.step()
        # Both full-split losses are evaluated on the same end-of-epoch weights.
        model.eval()
        with torch.inference_mode():
            vpred=model(vx)
            err=(vpred-vy).abs()*ANGLE_LIMIT
            val=float(err.mean())
            cross_mae=float(err[cross_mask].mean())
            train_loss=float(nn.functional.smooth_l1_loss(model(tx),ty,beta=.18))
            val_loss=float(nn.functional.smooth_l1_loss(vpred,vy,beta=.18))
        score=.5*(val+cross_mae) if expanded else val
        row={"epoch":epoch,"training_loss":train_loss,"validation_loss":val_loss,"lr":opt.param_groups[0]["lr"],
             "validation_mae_rad":val,"validation_cross_slope_mae_rad":cross_mae,"selection_score_rad":score}
        history.append(row)
        if log_path:
            with log_path.open("a",encoding="utf8") as stream:
                stream.write(json.dumps(row,allow_nan=False)+"\n")
        if score < best_score:
            best_score,best_epoch = score,epoch
            best = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch%25==0 or epoch==1:
            print(f"epoch {epoch}/{epochs}: train {train_loss:.5f}, validation {val_loss:.5f}, "
                  f"cross-slope MAE {math.degrees(cross_mae):.3f} deg, best epoch {best_epoch}",flush=True)
        if scheduler and epoch:
            scheduler.step()
    model.load_state_dict(best)
    weights = {"mean":mean,"std":std}
    for i,layer in enumerate((model[0],model[2],model[4])):
        weights[f"w{i}"] = layer.weight.detach().cpu().numpy().T.copy()
        weights[f"b{i}"] = layer.bias.detach().cpu().numpy().copy()
    with torch.no_grad():
        pp = model(vx).cpu().numpy().ravel()*ANGLE_LIMIT
    truth = np.concatenate([r[3] for r in valid])
    sloped = np.abs(truth)>.045
    flat = truth==0.
    metrics = {"training_rows":len(x),"validation_rows":len(vx),"best_epoch":best_epoch,
               "training_episodes":len(train),"validation_episodes":len(valid),
               "validation_cross_slope_rows":int(cross_mask.sum()),"hidden":hidden,
               "loss":"SmoothL1(beta=0.18), target normalized by 0.17 rad",
               "epoch_history":history,"best_metrics":next(r for r in history if r["epoch"]==best_epoch),
               "validation_mae_rad":next(r["validation_mae_rad"] for r in history if r["epoch"]==best_epoch),
               "validation_mae_by_epoch_rad":[row["validation_mae_rad"] for row in history],
               "slope_sign_accuracy":float(np.mean(pp[sloped]*truth[sloped]>0)),
               "zero_slope_false_active_fraction":float(np.mean(np.abs(pp[flat])>DEADBAND)),
               "zero_predictor_validation_mae_rad":float(np.abs(truth).mean()),
               "train_label_mean_rad":float(y.mean()),"device":str(device),
               "gpu":torch.cuda.get_device_name(device),"torch_version":torch.__version__}
    return weights,metrics


def export_estimator(weights,path):
    # A standalone learned graph remains available even if physical gate selection
    # retains the previous actor; inputs are exactly the original raw 100 observations.
    nodes=[helper.make_node("Gather",["actor_obs","features"],["x"],axis=1),
           helper.make_node("Sub",["x","mean"],["center"]),
           helper.make_node("Div",["center","std"],["norm"])]
    prev="norm"
    for i in range(3):
        nodes.extend([helper.make_node("MatMul",[prev,f"w{i}"],[f"lin{i}"]),
                      helper.make_node("Add",[f"lin{i}",f"b{i}"],[f"aff{i}"]),
                      helper.make_node("Tanh",[f"aff{i}"],[f"h{i}"])])
        prev=f"h{i}"
    nodes.append(helper.make_node("Mul",[prev,"rad"],["cross_slope_rad"]))
    arrays=dict(weights,features=FEATURES,rad=np.float32(ANGLE_LIMIT))
    graph=helper.make_graph(nodes,"body_cross_slope",
                            [helper.make_tensor_value_info("actor_obs",onnx.TensorProto.FLOAT,[None,100])],
                            [helper.make_tensor_value_info("cross_slope_rad",onnx.TensorProto.FLOAT,[None,1])],
                            initializer=[numpy_helper.from_array(np.asarray(v),k) for k,v in arrays.items()])
    model=helper.make_model(graph,opset_imports=[helper.make_opsetid("",13)],ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model,path)


def write_actor(weights,gains,base,path):
    model = onnx.load(base)
    graph = model.graph
    raw = graph.input[0].name
    if graph.input[0].type.tensor_type.shape.dim[-1].dim_value != 100:
        raise ValueError("Expected a 100-element Holosoma policy")
    if not np.any(gains):
        onnx.save(model,path)
        return
    prefix = "proprio_slope_"
    nodes = []
    def constant(name,value):
        name=prefix+name
        graph.initializer.append(numpy_helper.from_array(np.asarray(value),name))
        return name
    def node(op,name,inputs,**attrs):
        name=prefix+name
        nodes.append(helper.make_node(op,inputs,[name],**attrs))
        return name
    def scalar(name,value):
        return constant(name,np.float32(value))
    h=node("Gather","features",[raw,constant("indices",FEATURES)],axis=1)
    h=node("Sub","center",[h,constant("mean",weights["mean"])])
    h=node("Div","normalize",[h,constant("std",weights["std"])])
    for i in range(3):
        h=node("MatMul",f"linear{i}",[h,constant(f"w{i}",weights[f"w{i}"])])
        h=node("Add",f"affine{i}",[h,constant(f"b{i}",weights[f"b{i}"])])
        h=node("Tanh",f"h{i}",[h])
    angle=node("Mul","rad",[h,scalar("limit",ANGLE_LIMIT)])
    mag=node("Abs","abs_angle",[angle])
    mag=node("Sub","excess",[mag,scalar("deadband",DEADBAND)])
    mag=node("Relu","active",[mag])
    signed=node("Mul","signed_effect",[mag,node("Sign","sign",[angle])])
    cmd=node("Gather","xy",[raw,constant("xy_index",np.array([33,34],np.int64))],axis=1)
    speed=node("ReduceL1","speed",[cmd],axes=[1],keepdims=1)
    speed=node("Mul","gate_speed",[speed,scalar("translation_scale",2.5)])
    gate=node("Min","gate",[speed,scalar("one",1.)])
    effect=node("Mul","gated_effect",[signed,gate])
    vector=np.zeros(100,np.float32)
    vector[34],vector[32]=gains
    delta=node("Mul","delta",[effect,constant("gains",vector)])
    adapted=node("Add","obs",[raw,delta])
    for original in graph.node:
        for i,key in enumerate(original.input):
            if key==raw:
                original.input[i]=adapted
    for i,n in enumerate(nodes):
        graph.node.insert(i,n)
    onnx.checker.check_model(model)
    onnx.save(model,path)


def flat_test(seed,path):
    sim=G1Sim(policy_path=path)
    rng=np.random.default_rng(seed)
    speed=float(rng.uniform(.43,.55))
    turn=float(rng.choice([-1.,1.])*.20)
    xys=[]
    maximum=475
    for i in range(maximum):
        cmd=(speed,0.,0.) if i<275 else ((0.,0.,turn) if i<375 else (0.,0.,0.))
        sim.step(cmd)
        xys.append(sim.data.qpos[:2].copy())
        if sim.fallen():
            break
    xy=np.asarray(xys)
    fallen=sim.fallen()
    drift=float(np.linalg.norm(xy[405:]-xy[405],axis=1).max()) if len(xy)>405 else None
    lateral=float(np.abs(xy[:,1]).max())
    return {"kind":"flat","seed":seed,"fallen":fallen,
            "passed":bool(not fallen and drift is not None and drift<=.12 and lateral<=.65),
            "max_lateral_error_m":lateral,"stop_drift_m":drift}


def physics(task):
    kind,seed,path=task
    if kind=="flat":
        return flat_test(seed,path)
    return rough_run((kind,seed,path),sim_factory=G1Sim)


def panel(seed,per_sign=2,controls=1):
    # Select both bank directions without using policy outcomes.
    signs={-1:[],1:[]}
    for idx in range(seed,seed+100):
        _,_,_,geometry,_=surface("cross_slope",idx)
        key=1 if geometry["slope_deg"]>0 else -1
        if len(signs[key])<per_sign:
            signs[key].append(idx)
        if all(len(rows)==per_sign for rows in signs.values()):
            break
    return ([("cross_slope",i) for side in signs.values() for i in side]
            + [(k,seed+101+10*repeat+j) for repeat in range(controls)
               for j,k in enumerate(("flat","gravel","stairs"))])


def summary(rows):
    falls=sum(row["fallen"] for row in rows)
    zeros=[row for row in rows if row["kind"]!="cross_slope"]
    slope=[row for row in rows if row["kind"]=="cross_slope"]
    return (falls, sum(not row["passed"] for row in zeros),
            sum(not row["passed"] for row in slope),
            float(np.mean([min(2.,r["max_lateral_error_m"]) for r in slope])),
            float(np.mean([min(2.,r["max_lateral_error_m"]) for r in zeros])))


def evaluate(pool,weights,gains,base,cases,temp):
    rows=[]
    for idx,gain in enumerate(gains):
        path=temp/f"candidate_{idx}.onnx"
        write_actor(weights,gain,base,path)
        results=list(pool.map(physics,[(kind,seed,path) for kind,seed in cases]))
        rows.append({"gains_vy_wz":gain,"rank":summary(results),"episodes":results})
        print("physics",gain,rows[-1]["rank"],flush=True)
    return rows


def select_physics(rows,expanded):
    baseline=rows[0]["episodes"]
    for candidate in rows:
        protected=[(b["kind"],b["seed"]) for b,r in zip(baseline,candidate["episodes"])
                   if b["kind"]!="cross_slope" and ((b["passed"] and not r["passed"])
                                                    or (not b["fallen"] and r["fallen"]))]
        candidate["non_slope_regressions"]=protected
    eligible=[r for r in rows if not expanded or not r["non_slope_regressions"]]
    return min(eligible,key=lambda r:r["rank"])


def main():
    import torch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--protocol",choices=["expanded","legacy"],default="expanded")
    p.add_argument("--epochs",type=int)
    p.add_argument("--train-episodes",type=int)
    p.add_argument("--validation-episodes",type=int)
    p.add_argument("--train-start",type=int)
    p.add_argument("--validation-start",type=int)
    p.add_argument("--batch-size",type=int,default=512)
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--collector-policy",type=Path,help="Use this deployed controller for two of every three blocks of layouts")
    p.add_argument("--warm-start",type=Path)
    p.add_argument("--lr",type=float,default=.002)
    p.add_argument("--cosine",action="store_true")
    p.add_argument("--save-data",action="store_true")
    p.add_argument("--gain-seed-offset",type=int,default=0)
    args=p.parse_args()
    expanded=args.protocol=="expanded"
    for key,new,old in [("epochs",210,75),("train_episodes",432,54),("validation_episodes",96,18),
                        ("train_start",6110100,6100100),("validation_start",6115100,6105100)]:
        if getattr(args,key) is None:
            setattr(args,key,new if expanded else old)
    device=torch.device(args.device)
    if device.type!="cuda" or not torch.cuda.is_available():
        p.error("This run requires an available CUDA device for the supervised fit")
    if min(args.workers,args.epochs,args.batch_size)<1 or min(args.train_episodes,args.validation_episodes)<6:
        p.error("workers/epochs/batch-size must be positive, and each split needs at least six episodes")
    train_ids=set(range(args.train_start,args.train_start+args.train_episodes))
    valid_ids=set(range(args.validation_start,args.validation_start+args.validation_episodes))
    if train_ids & valid_ids:
        p.error("Training and validation layout seeds overlap")
    args.base=args.base.resolve()
    args.out.mkdir(parents=True,exist_ok=False)
    # Spawn workers so Linux never forks an existing CUDA runtime.
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn")) as pool:
        def gather(start,n):
            kinds=EXPANDED_KINDS if expanded else KINDS
            jobs=[(start+i,kinds[i%len(kinds)],
                   args.collector_policy if args.collector_policy and (i//len(kinds))%3!=0 else args.base,
                   args.protocol) for i in range(n)]
            rows=[]
            for row in pool.map(collect,jobs):
                rows.append(row)
                if len(rows)%48==0 or len(rows)==n:
                    print(f"collected {len(rows)}/{n} (layout start {start})",flush=True)
            return rows
        train=gather(args.train_start,args.train_episodes)
        valid=gather(args.validation_start,args.validation_episodes)
        if args.save_data:
            from export_datasets_v3 import stage_shards
            folder=args.out/"data"
            folder.mkdir()
            schema={"features":FEATURES.tolist(),"label":"body transverse ground angle in radians",
                    "on_policy_recipe":str(args.collector_policy) if args.collector_policy else None,
                    "sampler":"Two of each three full terrain blocks use the deployed controller when supplied."}
            for split,rows in (("train",train),("validation",valid)):
                groups=[(i,r[1],r[0],len(r[3])) for i,r in enumerate(rows)]
                schema[split]=stage_shards(folder,split,np.concatenate([r[2] for r in rows]),
                                             np.concatenate([r[3] for r in rows]),groups,32_000_000)
            (folder/"manifest.json").write_text(json.dumps(schema,indent=2),encoding="utf8")
        print("samples:",sum(len(r[2]) for r in train),"training,",sum(len(r[2]) for r in valid),"validation",flush=True)
        weights,metrics=fit(train,valid,device,args.epochs,args.out/"epochs.jsonl",args.batch_size,expanded,
                            args.warm_start,args.lr,args.cosine)
        np.savez_compressed(args.out/"slope_estimator.npz",**weights,features=FEATURES,
                            angle_limit_rad=ANGLE_LIMIT,deadband_rad=DEADBAND)
        print("held-out estimator MAE (degrees)",math.degrees(metrics["validation_mae_rad"]),flush=True)
        export_estimator(weights,args.out/"slope_estimator.onnx")
        hold=np.concatenate([r[2] for r in valid])
        full_obs=np.zeros((len(hold),100),np.float32)
        full_obs[:,FEATURES]=hold
        ort_y=_session((args.out/"slope_estimator.onnx").resolve()).run(None,{"actor_obs":full_obs})[0][:,0]
        target=np.concatenate([r[3] for r in valid])
        ort_mae=float(np.mean(np.abs(ort_y-target)))
        if abs(ort_mae-metrics["validation_mae_rad"])>1e-5:
            raise RuntimeError("Standalone ONNX disagrees with selected estimator validation MAE")
        metrics["standalone_onnx_validation_mae_rad"]=ort_mae
        (args.out/"estimator_metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False),encoding="utf8")
        gains=[(0.,0.),(.8,0.),(1.6,0.),(2.4,0.),(.8,.9),(.8,-.9),(1.6,.9),(1.6,-.9),
               (0.,.9),(0.,-.9),(-.8,0.)]
        selection=panel(6200100+args.gain_seed_offset)
        validation=panel(6300100+args.gain_seed_offset)
        if expanded:
            # Round two's 0.9 yaw gain reduced lateral error but still exceeded the
            # lane limit; compare stronger yaw corrections in both gain dimensions.
            gains=[(0.,0.),(0.,.9),(.8,.9),(1.6,.9),(0.,1.4),(.8,1.4),(1.6,1.4),
                   (0.,2.),(.8,2.),(1.6,2.),(2.4,1.4),(2.4,2.)]
            selection=panel(6210100+args.gain_seed_offset,per_sign=3)
            validation=panel(6310100+args.gain_seed_offset,per_sign=3,controls=2)
        if (train_ids|valid_ids) & {seed for _,seed in selection+validation}:
            raise ValueError("Supervised and physical panel layout seeds overlap")
        results_dir=args.out.resolve()
        # Fresh directories avoid process-local ORT cache reusing a different
        # candidate written under an earlier filename.
        with TemporaryDirectory() as d:
            development=evaluate(pool,weights,gains,args.base,selection,Path(d))
        proposed=select_physics(development,expanded)["gains_vy_wz"]
        nonzero=min((r for r in development if np.any(r["gains_vy_wz"])),
                    key=lambda r:(bool(r["non_slope_regressions"]),r["rank"]))
        write_actor(weights,nonzero["gains_vy_wz"],args.base,results_dir/"candidate_gait.onnx")
        finalists=list(dict.fromkeys([(0.,0.),proposed]))
        with TemporaryDirectory() as d:
            held=evaluate(pool,weights,finalists,args.base,validation,Path(d))
    selected=select_physics(held,expanded)
    write_actor(weights,selected["gains_vy_wz"],args.base,results_dir/"gait.onnx")
    plain,adapted=(_session(p) for p in (args.base,results_dir/"gait.onnx"))
    # Randomize every non-command channel; a stopped command must preserve the base action.
    rng=np.random.default_rng(6810999)
    delta=0.
    for _ in range(24):
        obs=rng.normal(0,.5,(1,100)).astype(np.float32)
        obs[:,32:35]=0
        a=plain.run(None,{"actor_obs":obs})[0]
        b=adapted.run(None,{"actor_obs":obs})[0]
        delta=max(delta,float(np.abs(a-b).max()))
    if delta>1.e-5:
        raise RuntimeError(f"Failed zero-command parity: {delta}")
    report={"base":str(args.base),"base_sha256":hashlib.sha256(args.base.read_bytes()).hexdigest(),
            "collector_policy":str(args.collector_policy) if args.collector_policy else None,
            "warm_start":str(args.warm_start) if args.warm_start else None,
            "learning_rate":args.lr,"cosine":args.cosine,"gain_seed_offset":args.gain_seed_offset,
            "protocol":args.protocol,"epochs":args.epochs,"batch_size":args.batch_size,
            "candidate_gait_gains_vy_wz":nonzero["gains_vy_wz"],
            "selected_is_previous_base":not bool(np.any(selected["gains_vy_wz"])),
            "supervised_train":[(r[0],r[1],len(r[2])) for r in train],
            "supervised_validation":[(r[0],r[1],len(r[2])) for r in valid],"estimator":metrics,
            "development":development,"independent_validation":held,"selected":selected,
            "features":FEATURES.tolist(),"angle_limit_rad":ANGLE_LIMIT,"deadband_rad":DEADBAND,
            "selection_order":["falls","flat/gravel/stair failures","cross-slope failures",
                               "cross-slope mean max lateral error","other mean max lateral error"],
            "zero_command_max_action_diff":delta,"physical_gain_candidates":gains}
    (args.out/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    print("selected",selected["gains_vy_wz"],"independent panel",selected["rank"],flush=True)


if __name__=="__main__":
    main()
