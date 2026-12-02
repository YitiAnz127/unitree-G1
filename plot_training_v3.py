"""Plot recorded round-three training histories. Runs with no saved history are skipped."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import numpy as np


ROOT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, GREY = "#246392","#c46027","#187e70","#6b7280"
AVAILABLE = {font.name for font in font_manager.fontManager.ttflist}
CJK = next((name for name in ("Microsoft YaHei","Noto Sans CJK SC","WenQuanYi Micro Hei","SimHei")
            if name in AVAILABLE),None)


def tr(chinese,english):
    return chinese if CJK else english


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def start(title, width=7.7, columns=1):
    fig,axes = plt.subplots(1,columns,figsize=(width,4.35),squeeze=False)
    fig.subplots_adjust(left=.115 if columns==1 else .075,right=.975,bottom=.18,top=.74,wspace=.34)
    fig.text(.115 if columns==1 else .075,.95,title,va="top",fontsize=16,fontweight="bold")
    for ax in axes.flat:
        ax.grid(axis="y",lw=.65,color="#dce3e8")
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["left","bottom"]].set_color("#99a5af")
        ax.tick_params(axis="both",labelsize=9,length=3,color="#8997a2")
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True,nbins=7,min_n_ticks=2))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
    return fig,axes[0]


def legend(ax):
    ax.legend(fontsize=9,loc="best",frameon=True,facecolor="white",edgecolor="none",framealpha=.87)


def line(ax,x,y,label,color,style="-",points=False):
    if len(x)!=len(y) or not np.isfinite(y).all():
        raise ValueError(f"Invalid series {label}")
    ax.plot(x,y,style,lw=1.85,color=color,label=label,marker="o" if points or len(x)==1 else None,ms=3.8)


def chosen(ax,x,y,epoch):
    if epoch is None or epoch not in x:
        return
    ax.axvline(epoch,color=GREY,lw=.9,ls=":",zorder=1)
    ax.scatter([epoch],[y[x.index(epoch)]],marker="D",s=48,facecolor="white",
               edgecolor="#2b343c",linewidth=1.2,zorder=5)


def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=185,facecolor="white",bbox_inches="tight",pad_inches=.20)
    plt.close(fig)
    print(path,flush=True)


def loss_plot(rows,epoch,key_train,key_val,title,ylabel,path,hint):
    if not rows:
        return
    x = [int(r["epoch"]) for r in rows]
    y = [r[key_train] for r in rows]
    fig,(ax,) = start(title)
    validation = [(int(r["epoch"]),r[key_val]) for r in rows if r.get(key_val) is not None]
    line(ax,x,y,tr("训练","Training"),BLUE)
    if validation:
        vx,vy = map(list,zip(*validation))
        line(ax,vx,vy,tr("验证","Validation"),ORANGE,"--")
        chosen(ax,vx,vy,epoch)
    else:
        chosen(ax,x,y,epoch)
    epoch_note = (tr("选中轮次","Selected epoch")+f" {epoch}" if epoch is not None
                  else tr("尚无已保存的选模轮次","No saved checkpoint selection yet"))
    ax.set(xlabel=tr("训练轮次","Epoch"),ylabel=ylabel)
    ax.set_title(epoch_note+"   ·   "+hint,loc="left",fontsize=10,color=GREY,pad=13)
    legend(ax)
    save(fig,path)


def proprio_history(folder):
    for name in ("estimator_metrics.json","training.json","epoch_history.json","epochs.jsonl"):
        path=folder/name
        if not path.exists():
            continue
        if path.suffix==".jsonl":
            # Ignore only a still-open last record. All complete records must parse.
            text=path.read_text(encoding="utf-8-sig")
            parts=text.splitlines()
            if parts and not text.endswith(("\n","\r")):
                try:
                    json.loads(parts[-1])
                except json.JSONDecodeError:
                    parts.pop()
            return [json.loads(s) for s in parts if s.strip()],None
        obj=read(path)
        if isinstance(obj,list):
            return obj,None
        metrics=obj.get("estimator",obj)
        rows=metrics.get("epoch_history",metrics.get("history",[]))
        if rows:
            return rows,metrics.get("best_epoch")
    return [],None


def feedback(folder,path,title):
    source=folder/"training.json"
    if not source.exists():
        return
    data=read(source)
    rows=data.get("history",[])
    if not rows:
        return
    x=[int(r["generation"]) for r in rows]
    stage=data["selected"]["generation"]
    label=tr("选中第","Selected generation ")+str(stage)+(tr("代","") if CJK else "")
    if stage==0:
        label=tr("选中初始控制器（第 0 代）","Initial controller selected (generation 0)")
    if not data.get("completed"):
        label += tr("（当前记录）"," (to date)")
    fig,(ax,bx)=start(title,11.7,2)
    ax.set_title(tr("全体候选 · 粗糙地形训练","Population · rough-terrain training"),loc="left",fontsize=11)
    for key,name,color,style in (("population_rough_mean_return",tr("平均","Mean"),BLUE,"-"),
                                 ("population_rough_best_return",tr("最好","Best"),GREEN,"--")):
        line(ax,x,[r[key] for r in rows],name,color,style,True)
    bx.set_title(tr("入围候选 · 混合任务训练与固定验证","Shortlist · mixed training and fixed validation"),
                 loc="left",fontsize=11)
    for key,name,color,style in (("training_mean_return",tr("训练平均","Training mean"),BLUE,"-"),
                                 ("training_best_return",tr("训练最好","Training best"),GREEN,"--")):
        line(bx,x,[r[key] for r in rows],name,color,style,True)
    vx=x.copy()
    vy=[r["validation_return"] for r in rows]
    if data.get("initial_validation") is not None:
        vx.insert(0,0);vy.insert(0,data["initial_validation"]["return"])
    line(bx,vx,vy,tr("固定验证","Fixed validation"),ORANGE,"-",True)
    chosen(bx,vx,vy,stage)
    for panel in (ax,bx):
        panel.set(xlabel=tr("搜索代数","Generation"),ylabel=tr("仿真回报","Simulation return"))
        legend(panel)
    fig.text(.075,.84,label,fontsize=10,color=GREY)
    save(fig,path)


def navigation(folder,path):
    source=folder/"training.json"
    if not source.exists():
        return
    data=read(source)
    rows=data.get("generations",[])
    if not rows:
        return
    validation=data.get("validation",[])
    fig,axes=start(tr("导航速度控制的物理回报","Physical return of navigation control"),10.9 if validation else 7.7,
                   2 if validation else 1)
    ax=axes[0]
    x=list(range(1,len(rows)+1))
    means=[np.mean([c["summary"]["reward"] for c in row["candidates"]]) for row in rows]
    winners=[row["candidates"][row["best"]]["summary"]["reward"] for row in rows]
    paired=[np.mean([r["reward"] for r in row["paired_baseline"]]) for row in rows]
    line(ax,x,means,tr("候选平均","Candidate mean"),BLUE,"-",True)
    line(ax,x,winners,tr("当代入选","Generation winner"),GREEN,"--",True)
    line(ax,x,paired,tr("同布局原策略","Paired baseline"),GREY,":",True)
    ax.set(xlabel=tr("搜索代数","Generation"),ylabel=tr("导航回报","Navigation return"))
    ax.set_title(tr("训练布局","Training layouts"),loc="left",fontsize=11)
    legend(ax)
    if validation:
        bx=axes[1]
        values=[r["summary"]["reward"] for r in validation]
        ids=list(range(len(values)))
        sel=int(data["selected"])
        if not 0<=sel<len(values):
            raise ValueError("Invalid selected navigation index")
        bx.bar(ids,values,color=[ORANGE if i==sel else "#91a8b9" for i in ids],width=.57)
        bx.axhline(0,color=GREY,lw=.65)
        bx.set_xticks(ids,labels=[tr("原策略","Baseline") if i==0 else str(i) for i in ids])
        bx.set(xlabel=tr("终验候选编号","Finalist ID"),ylabel=tr("导航回报","Navigation return"))
        bx.set_title(tr("一次性固定验证","One-time fixed validation"),loc="left",fontsize=11)
        matches=[i+1 for i,r in enumerate(rows) if any(c.get("weights")==validation[sel].get("weights")
                 for c in r["candidates"]) and validation[sel].get("weights") is not None]
        text=(tr("选中原策略","Baseline selected") if sel==0 else tr("终验选中候选","Selected finalist ")+str(sel))
        if sel and matches:
            text+=tr("，出现于第 "," · observed in generation ")+", ".join(map(str,matches))+tr(" 代","")
        fig.text(.075,.84,text,fontsize=10,color=GREY)
    save(fig,path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=ROOT/"runs/round3")
    p.add_argument("--out",type=Path,help="Output directory, defaults to RUNS/curves")
    p.add_argument("--feedback",type=Path,help="Override the final feedback run directory")
    p.add_argument("--navigation",type=Path,help="Override the navigation run directory")
    args=p.parse_args()
    dest=args.out or args.runs/"curves"
    plt.rcParams.update({"font.family":CJK or "DejaVu Sans","axes.unicode_minus":False,
                         "text.color":"#23323e","axes.labelcolor":"#314552",
                         "axes.labelsize":10,"xtick.color":"#526371","ytick.color":"#526371"})
    path=args.runs/"perception/perception_metrics.json"
    if path.exists():
        metrics=read(path)
        loss_plot(metrics["history"],metrics.get("selected_epoch"),"train_bce","validation_bce",
                  tr("深度感知分类器的训练损失","Depth perception classifier loss"),tr("二元交叉熵（BCE）","Binary cross-entropy (BCE)"),
                  dest/"perception_loss.png",tr("多标签障碍与边缘判别","Multilabel obstacle and edge detection"))
    rows,epoch=proprio_history(args.runs/"proprio")
    loss_plot(rows,epoch,"training_loss","validation_loss",tr("本体坡度估计的训练损失","Proprioceptive slope estimator loss"),
              "SmoothL1 (β = 0.18)",dest/"proprio_loss.png",tr("坡度标签以 0.17 rad 归一化","Slope target normalized by 0.17 rad"))
    feedback(args.runs/"feedback_pilot",dest/"feedback_pilot_reward.png",tr("先导反馈策略的仿真回报","Pilot feedback policy return"))
    feedback(args.feedback or args.runs/"feedback",dest/"feedback_reward.png",tr("最终反馈训练的仿真回报","Main feedback policy return"))
    navigation(args.navigation or args.runs/"navigation",dest/"navigation_reward.png")


if __name__=="__main__":
    main()
