"""Plot complete implied-pair precision by evaluated exposure and recovery."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import run
from diagnose import DEST
from inputs import read_json


def main():
    rows = read_json(DEST)["rows"]
    chosen = ("dexter_c0_0.3_31", "dexter_c50_0.3_31","dexter_c100_0.3_31",
              "musicbrainz_0.35_31","wdc_-1_31")
    selected = [next(r for r in rows if r["id"]==name) for name in chosen]
    fig, axes = plt.subplots(2,5, figsize=(15,6),sharey=True,layout="constrained")
    designs=(("utility","#18735e","-"),("consistency","#ac5128",":"),("disjoint","#3f529a","--"))
    for column,row in enumerate(selected):
        for name,color,style in designs:
            curve=row["curves"][name]
            for ax,x in zip(axes[:,column],("exposure","recovery")):
                xs=[(p[x]/row["eligible"]["exposure"] if x=="exposure" else p[x])*100 for p in curve]
                ys=[p["precision"]*100 for p in curve]
                ax.plot(xs,ys,style,color=color,label=name,linewidth=1.5)
                ax.axhline(50,color="#aab0b1",linewidth=.7)
                ax.set_xlim(left=0)
                ax.set_ylim(0,102)
                ax.grid(axis="y",alpha=.16)
        axes[0,column].set_title(f"{row['dataset'].replace('_',' ').title()}  {row['threshold']:g}")
        axes[0,column].set_xlabel("Eligible pair exposure (%)")
        axes[1,column].set_xlabel("Cross-component misses recovered (%)")
    for ax in axes[:,0]:
        ax.set_ylabel("Added-pair precision (%)")
    axes[0,0].legend(frameon=False,loc="upper right",fontsize=8)
    fig.suptitle("Frozen V2 candidate rankings on seed 31",fontsize=16)
    output=DEST.with_name("GRAPHCR_V2_RANKING_CURVES.png")
    with run.atomic_file(output) as temp:
        fig.savefig(temp,format="png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    main()

