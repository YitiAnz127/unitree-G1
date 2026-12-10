"""Plot real fourth-round loss and return histories without cross-scale averaging."""
import argparse
from pathlib import Path

from plot_training_v3 import (BLUE,GREEN,ORANGE,CJK,chosen,feedback,legend,line,
                              loss_plot,plt,proprio_history,read,save,start,tr)


def returns(folder, dest, title):
    data=read(folder/"training.json")
    hist=data["history"]
    x=[r["generation"] for r in hist]
    validation=[data["initial_validation"]["return"]]+[r["validation"]["return"] for r in hist]
    fig,(ax,bx)=start(title,11.7,2)
    line(ax,x,[r["training_mean_return"] for r in hist],tr("入围平均","Shortlist mean"),BLUE,points=True)
    line(ax,x,[r["training_best_return"] for r in hist],tr("入围最高","Shortlist best"),GREEN,"--",True)
    ax.set(title=tr("本代训练布局","Fresh training layouts"),xlabel=tr("代","Generation"),
           ylabel=tr("物理回合回报","Physics return"))
    vx=[0]+x
    line(bx,vx,validation,tr("固定验证回报","Fixed validation return"),ORANGE,points=True)
    chosen(bx,vx,validation,data["selected"]["generation"])
    bx.set(title=tr("配对验证与选中的代","Paired validation and selected generation"),
           xlabel=tr("代","Generation"),ylabel=tr("物理回合回报","Physics return"))
    legend(ax);legend(bx)
    save(fig,dest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=Path(__file__).resolve().parent/"runs/round4")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    dest=a.out or a.runs/"curves"
    plt.rcParams.update({"font.family":CJK or "DejaVu Sans","axes.unicode_minus":False,
                         "text.color":"#23323e","axes.labelcolor":"#314552"})
    data=read(a.runs/"perception/perception_metrics.json")
    loss_plot(data["history"],data["selected_epoch"],"train_bce","validation_bce",
              tr("前方通行感知","Traversability perception"),"BCE",dest/"perception_loss.png",
              tr("各布局分开采样","Disjoint scene splits"))
    rows,epoch=proprio_history(a.runs/"proprio")
    loss_plot(rows,epoch,"training_loss","validation_loss",tr("本体横坡角估计","Proprioceptive bank angle"),
              "SmoothL1",dest/"proprio_loss.png",tr("第 0 轮为续训起点","Epoch 0 is the warm start"))
    feedback(a.runs/"blind",dest/"blind_reward.png",tr("本体反馈搜索","Proprioceptive feedback search"))
    returns(a.runs/"preview",dest/"preview_reward.png",tr("测距预瞄训练","Range preview training"))
    returns(a.runs/"stride",dest/"stride_reward.png",tr("步频与路径反馈训练","Stride and path tracking"))


if __name__=="__main__":
    main()
