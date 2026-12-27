"""Plot a recorded or replayed numerical result, with no private model inputs."""
from pathlib import Path
import argparse
import json
import statistics
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
ARMS=["strict","uniform75","confidence75","reject75"]
LABELS=["All constraints","Equal vote","Graded vote","One rejection"]
COLORS=["#243b67","#738fc9","#d86639","#b8a265"]

def make_figure(result):
    fig,axs=plt.subplots(2,3,figsize=(13,7.2),layout="constrained")
    titles=["Lumine face shell · 10 true-camera holdouts","Keqing hair tail · 8 true-camera holdouts"]
    for row,(key,title) in enumerate(zip(["face_shell","tail"],titles)):
        data=result[key]["arms"]; x=np.arange(4)
        for j,(pose,label) in enumerate([("nominal","Nominal cameras"),("estimated","Estimated training cameras")]):
            vals=[data[f"{pose}-{a}"]["known_held"] for a in ARMS]
            off=-.17 if j==0 else .17
            b=axs[row,0].bar(x+off,[v["mean_iou"] for v in vals],width=.31,
                            color=COLORS,alpha=1 if j==0 else .48,
                            hatch="" if j==0 else "//",label=label)
            axs[row,0].scatter(x+off,[v["min_iou"] for v in vals],color="#333333",s=14,zorder=3)
            for v,bar in zip(vals,b):
                axs[row,0].text(bar.get_x()+bar.get_width()/2,bar.get_height()+.012,f'{v["mean_iou"]:.2f}',ha='center',fontsize=8)
            for col,metric in [(1,"false_positive_over_target"),(2,"false_negative_over_target")]:
                y=[statistics.mean(q[metric] for q in r["views"] if q[metric] is not None) for r in vals]
                axs[row,col].bar(x+off,y,width=.31,color=COLORS,alpha=1 if j==0 else .48,hatch="" if j==0 else "//")
        axs[row,0].set_title(title+"\nMean IoU (bar) · minimum (dot)",fontsize=11)
        axs[row,0].set_ylim(0,1.02)
        axs[row,1].set_title("Excess foreground / true foreground")
        axs[row,2].set_title("Missed foreground / true foreground")
        axs[row,1].set_ylim(0,max(1.30,axs[row,1].get_ylim()[1]))
        axs[row,2].set_ylim(0,max(.5,axs[row,2].get_ylim()[1]))
        for ax in axs[row]:
            ax.set_xticks(x,LABELS,rotation=15,ha="right",fontsize=9)
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",alpha=.15)
        axs[row,0].legend(fontsize=8,loc="upper right",frameon=False)
    fig.suptitle("Graded global silhouette confidence did not pass either actual-source case",fontsize=16)
    return fig

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,default=HERE/"recorded-result.json")
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args();fig=make_figure(json.loads(a.report.read_text()))
    if a.output.exists():raise FileExistsError(a.output)
    fig.savefig(a.output,dpi=130,bbox_inches="tight")
    plt.close(fig)
if __name__=="__main__":main()
