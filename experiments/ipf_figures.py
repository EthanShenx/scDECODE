"""Render five benchmark figures exclusively from archived server results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

METHODS=("scDECODE","CAMO","singIST","pseudobulk")
COLORS=dict(zip(METHODS,("#10635b","#a6532c","#65559b","#4d6474")))
TYPES={"macrophages":"Macrophages","vascular endothelial":"Vascular endothelium","fibroblasts":"Fibroblasts","AT2":"Alveolar type II"}
COHORTS={"GSE136831":"Adams · human","GSE141259":"Strunz · mouse","GSE135893":"Habermann · human","GSE234197_young":"Truchi, young · mouse"}
COLLECTION="HALLMARK_"


def read(path):
    return pd.read_table(path)


def pathway(s):
    return s.removeprefix(COLLECTION).replace("_"," ").lower()


def forest(axis,table,key,label,caption):
    for i,(_,row) in enumerate(table.iterrows()):
        mid,lo,hi=row[key],row.lower,row.upper
        if np.isfinite(mid):
            axis.scatter(mid,i,color=COLORS.get(row[label],"#10635b"),s=35,zorder=3)
        if np.isfinite(lo) and np.isfinite(hi):
            axis.plot([lo,hi],[i,i],color="#59636b",lw=2)
    axis.axvline(0,color="#777",ls="--",lw=1)
    axis.set_yticks(range(len(table)),table[label])
    axis.invert_yaxis()
    axis.set_xlabel(caption)


def save_figure(figure,dest,filename):
    for suffix in ("pdf","png"):
        final=dest/f"{filename}.{suffix}"
        temporary=final.with_suffix(f".tmp.{suffix}")
        options={"metadata":{"CreationDate":None,"ModDate":None}} if suffix=="pdf" else {"dpi":190}
        figure.savefig(temporary,bbox_inches="tight",facecolor="white",**options)
        temporary.replace(final)
    plt.close(figure)


def figure_grid(width,height,footer_size):
    fig=plt.figure(figsize=(width,height),layout="constrained")
    gs=fig.add_gridspec(3,2,height_ratios=[1,1,footer_size],wspace=.08,hspace=.12)
    grid=np.array([[fig.add_subplot(gs[i,j]) for j in range(2)] for i in range(2)])
    foot=fig.add_subplot(gs[2,:])
    foot.set_axis_off()
    return fig,grid,foot


def note(axis,message):
    axis.text(0,.5,message,ha="left",va="center",transform=axis.transAxes,fontsize=9.5,
              linespacing=1.5,color="#39494d")


def interval_points(axis,y,point,low,high,color,marker,label):
    axis.hlines(y,low,high,color=color,lw=1.8)
    axis.scatter(point,y,marker=marker,color=color,s=39,zorder=3,label=label)


def nomination_labels(rows):
    return [f"{pathway(p).capitalize()}\n{TYPES[c]}" for p,c in zip(rows.pathway,rows.cell_type)]


def agreement_heatmap(axis,agreement):
    pairs=agreement.assign(pair=agreement.method_a+" / "+agreement.method_b)
    scores=pairs.pivot(index="pair",columns="cell_type",values="rho")
    scores=scores.reindex(index=pd.unique(pairs.pair))
    axis.imshow(scores,aspect="auto",cmap="BrBG",vmin=-1,vmax=1)
    axis.set_yticks(np.arange(len(scores)),scores.index,fontsize=9)
    axis.set_xticks(np.arange(len(scores.columns)),[TYPES[c] for c in scores.columns],fontsize=9)
    for (i,j),v in np.ndenumerate(scores.to_numpy()):
        axis.text(j,i,f"{v:+.2f}" if np.isfinite(v) else "—",ha="center",va="center",
                  color="white" if abs(v)>.60 else "#203433",fontsize=10)
    axis.set_title("Discovery agreement on shared pathways")
    denom=sorted(pairs.shared_scores.unique())
    n=str(denom[0]) if len(denom)==1 else f"{denom[0]}–{denom[-1]}"
    axis.set_xlabel(f"Pairwise Spearman correlation  ·  {n} shared pathways per cell class")


def sensitivity_heatmap(axis,out):
    names=[("rankings","Young Truchi"),("aged","Aged Truchi"),("normalization","Common CPM scale"),
           ("aran","Aran, primary weights"),("aran_common","Aran, common genes")]
    values=[]
    labels=[]
    for folder,name in names:
        acc=read(out/folder/"macro_accuracy.tsv").set_index("method").reindex(METHODS)
        settings=json.loads((out/folder/"summary.json").read_text())
        classes=settings["eligible_cell_types"]
        targets=settings["externally_estimable_targets"]
        scope=(f"{len(classes)} classes" if len(classes)>1 else
               TYPES[classes[0]] if classes else "0 eligible targets")
        labels.append(name+"\n"+(scope if not classes else f"{scope} · {targets} targets"))
        values.append(acc.bottom.to_numpy(float))
    data=np.array(values)
    cmap=plt.get_cmap("BrBG").copy()
    cmap.set_bad("#efefed")
    axis.imshow(np.ma.masked_invalid(data),cmap=cmap,vmin=-1,vmax=1,aspect="auto")
    axis.set_yticks(np.arange(len(names)),labels,fontsize=8.5)
    axis.set_xticks(np.arange(len(METHODS)),METHODS,fontsize=9)
    for i,row in enumerate(data):
        if not np.isfinite(row).any():
            axis.text((len(METHODS)-1)/2,i,"Insufficient support",ha="center",va="center",color="#555")
            continue
        for j,v in enumerate(row):
            axis.text(j,i,f"{v:+.2f}" if np.isfinite(v) else "—",ha="center",va="center",
                      color="white" if abs(v)>.60 else "#203433")
    axis.set_title("Accuracy by cohort and measurement")
    axis.set_xlabel("Spearman correlation, averaged over eligible cell classes")


def draw(root,through=5):
    design=root/"analysis/design"
    out=root/"analysis/results"
    dest=out/"figures"
    dest.mkdir(exist_ok=True,parents=True)
    rankings=out/"rankings"
    panels=out/"panels"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":12,"axes.labelsize":10,
        "axes.titlelocation":"left","axes.spines.right":False,"axes.spines.top":False,"pdf.fonttype":42,
        "axes.labelcolor":"#222d34","text.color":"#222d34","axes.edgecolor":"#9aa3a4","figure.dpi":110})
    fig,axs=plt.subplots(1,2,figsize=(11,4.1),gridspec_kw={"width_ratios":[1.3,1]},layout="constrained")
    counts=read(design/"eligibility.tsv")
    counts=counts.pivot(index="cell_type",columns=["study","arm"],values="donors")
    order=["macrophages","vascular endothelial","fibroblasts","AT2"]
    counts=counts.reindex(index=order,columns=pd.MultiIndex.from_product([COHORTS.keys(),["control","case"]]))
    arr=counts.to_numpy()
    bg=np.where(arr<3,0,1)
    axs[0].imshow(bg,aspect="auto",cmap=LinearSegmentedColormap.from_list("eligibility",["#eed5c4","#dcece5"]),vmin=0,vmax=1)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            axs[0].text(j,i,f"{arr[i,j]:.0f}",ha="center",va="center")
    axs[0].set_yticks(range(4),[TYPES[t] for t in order])
    axs[0].set_xticks(range(8),["Ctrl","Case"]*4)
    for j,short in enumerate(["Adams","Strunz","Habermann","Truchi"]):
        axs[0].text(2*j+.5,-.67,short,ha="center",va="bottom",fontsize=9)
    axs[0].set_title("Donors with at least 20 cells",pad=30)
    axs[0].set_xlabel("Discovery                                    Replication")
    coverage=read(design/"pathway_coverage.tsv")
    retained=100*coverage.eligible/coverage.original
    axs[1].hist(retained,bins=np.arange(0,105,5),color="#438677",edgecolor="white")
    axs[1].axvline(25,color="#985638",ls="--")
    axs[1].set(xlabel="Original Hallmark genes retained (%)",ylabel="Pathways",xlim=(0,101),title="Discovery registry coverage")
    fig.suptitle("Cohorts and pathway eligibility",fontsize=16,fontweight="semibold")
    save_figure(fig,dest,"01_cohorts")
    if through==1:
        return
    score=read(root/"analysis/discovery/scores.tsv")
    target=read(rankings/"targets.tsv")
    sc=score[score.method.eq("scDECODE")].merge(target,on=["cell_type","pathway"])
    nominations=read(rankings/"nominations.tsv")
    fig,grid,foot=figure_grid(13.4,8.6,.37)
    axs=grid[0]
    for cell,t in sc.groupby("cell_type"):
        axs[0].scatter(t.human-t.mouse,t.signed_gap,label=TYPES.get(cell,cell),s=25,alpha=.7)
    axs[0].axvline(0,color="#aaa",lw=.8)
    axs[0].axhline(0,color="#aaa",lw=.8)
    axs[0].set(xlabel="Discovery human − mouse response",ylabel="Replication human − mouse response",
               title="Signed differences across registered pathways")
    axs[0].legend(frameon=False,fontsize=8)
    n=nominations.reset_index(drop=True)
    pos=np.arange(len(n))
    names=nomination_labels(n)
    axes=(axs[1],grid[1,0],grid[1,1])
    for ax in axes:
        ax.axvline(0,color="#899091",ls="--",lw=1)
        ax.set_yticks(pos,names,fontsize=9)
        ax.set_ylim(len(n)+.05,-.6)
    for y,species,color,shape in ((-.12,"human","#14786e","o"),(.12,"mouse","#a6532c","s")):
        interval_points(axs[1],pos+y,n[species+"_effect"],n[species+"_lo"],n[species+"_hi"],
                        color,shape,"Human IPF" if species=="human" else "Mouse day 14")
    axs[1].set_title("Signed responses in replication donors")
    axs[1].set_xlabel("Disease minus control [mean log₂(1 + CPM)]")
    axs[1].legend(frameon=False,fontsize=8,loc="lower right")
    ax=grid[1,0]
    ax.axvspan(-.25,.25,alpha=.11,color="#777")
    interval_points(ax,pos+.10,n.signed_gap,n.gap_lower_bonferroni,n.gap_upper_bonferroni,
                    "#17695d","o","Replication")
    ax.scatter(n.predicted_signed_gap,pos-.10,marker="D",edgecolor="#333e46",facecolor="white",
               s=35,zorder=3,label="Discovery")
    ax.set_title("Three prespecified cell-class nominations")
    ax.set_xlabel("Human minus mouse response")
    ax.legend(frameon=False,fontsize=8,loc="lower right",ncol=2)
    source=read(out/"orthogonal/spatial_donor_contrasts.tsv")
    spatial=source.set_index(["cell_type","pathway","mouse_day"],verify_integrity=True)
    if len(source)!=2*len(n):
        raise ValueError("Expected both spatial time points for every nomination")
    ax=grid[1,1]
    ax.set_yticks(pos,[pathway(p).capitalize() for p in n.pathway],fontsize=9)
    for day,offset,color,marker in [(7,-.12,"#356d9c","o"),(21,.12,"#a25835","s")]:
        keys=[(row.cell_type,row.pathway,day) for row in n.itertuples()]
        obs=spatial.loc[keys]
        interval_points(ax,pos+offset,obs.donor_tissue_gap,obs.lower_six_contrasts,obs.upper_six_contrasts,
                        color,marker,f"Mouse day {day}")
    ax.set_title("Independent spatial tissue contrasts")
    ax.set_xlabel("Human minus mouse response in donor-pooled lung regions")
    ax.legend(frameon=False,fontsize=8,loc="lower right",ncol=2)
    note(foot,"Donor pseudobulk whiskers show 95% intervals within species and simultaneous intervals for the three gaps. Shading marks the ±0.25 material-gap threshold.\n"
         "Spatial whiskers show simultaneous 95% intervals across six contrasts. Complement has a larger mouse response at both times in mixed lung tissue (Franzen et al., 2024).\n"
         "Independent histology localizes CTHRC1-positive fibroblasts in human IPF and mouse fibrosis (Tsukui et al., 2020).")
    fig.suptitle("Independent biological replication",fontsize=16,fontweight="semibold")
    save_figure(fig,dest,"02_replication")
    acc=read(rankings/"accuracy.tsv").query("placement == 'bottom'")
    comp=read(rankings/"paired_comparisons.tsv")
    fig,grid,foot=figure_grid(12.9,8.5,.25)
    axs=grid[0]
    for i,cell in enumerate(acc.cell_type.unique()):
        z=acc[acc.cell_type.eq(cell)].set_index("method").reindex(METHODS)
        axs[0].scatter(z.rho,np.arange(4)+.14*(i-.5),s=48,marker=("o","s","^")[i%3],label=TYPES.get(cell,cell),
                       c=[COLORS[m] for m in METHODS])
    axs[0].set_yticks(range(4),METHODS)
    axs[0].invert_yaxis()
    axs[0].set_xlim(-1.03,1.03)
    axs[0].axvline(0,color="#999",lw=.8)
    axs[0].set(xlabel="Spearman correlation with |human − mouse response| in replication",title="Accuracy within cell types")
    axs[0].legend(frameon=False,fontsize=8)
    forest(axs[1],comp,"difference","comparator","scDECODE minus comparator (Spearman correlation)")
    axs[1].set_title("Paired accuracy differences")
    agreement_heatmap(grid[1,0],read(rankings/"discovery_agreement.tsv"))
    levels=["opposite_direction","same_direction_unequal","concentrated_in_one_species","similar","unresolved"]
    counts=target.pattern.value_counts().reindex(levels,fill_value=0)
    ax=grid[1,1]
    bars=ax.barh(range(len(levels)),counts,color="#478477",height=.5)
    ax.bar_label(bars,fmt="%d",padding=4,fontsize=9)
    ax.set_yticks(range(len(levels)),["Opposite directions","Same direction, unequal","Concentrated in one species",
                                      "Similar","Unresolved"],fontsize=9)
    ax.invert_yaxis()
    ax.set(xlim=(0,max(counts.max()*1.15,1)),xlabel="Pathway–cell-class pairs",title="Response patterns in replication")
    total=len(target)
    fraction=acc.registered_coverage.min()
    coverage_note=("All four methods scored the full registered set." if np.isclose(fraction,1) else
                   f"Minimum registered coverage across methods and cell classes was {fraction:.0%}.")
    pattern_note=(f"All {total} pairs were unresolved, so their within-pattern accuracy equals the cell-class results above."
                  if counts["unresolved"]==total else f"{counts['unresolved']} of {total} pairs had unresolved patterns.")
    note(foot,coverage_note+" "+pattern_note+"\n"
         "The paired intervals are descriptive. Calibration showed undercoverage for the nominal simultaneous 95% procedure.")
    fig.suptitle("Mean pathway ranking accuracy",fontsize=16,fontweight="semibold")
    save_figure(fig,dest,"03_comparison")
    fig,grid,foot=figure_grid(13.3,8.9,.27)
    axs=grid[0]
    sensitivity_heatmap(axs[0],out)
    c=read(root/"analysis/calibration/scenarios.tsv")
    scenarios={"shared_response":"Shared response","composition_only":"Composition only","equal_accuracy":"Equal accuracy",
               "equal_heteroscedastic":"Equal accuracy, unequal variance","one_tied":"One comparator tied",
               "advantage_005":"True advantage 0.05","advantage_015":"True advantage 0.15",
               "advantage_030":"True advantage 0.30","human_mean_only":"Human mean response only"}
    nums=np.arange(len(c))
    axs[1].barh(nums,c.win_rate,color="#5e8e88")
    axs[1].errorbar(c.win_rate,nums,xerr=np.vstack([np.maximum(0,c.win_rate-c.win_rate_lo),np.maximum(0,c.win_rate_hi-c.win_rate)]),fmt="none",ecolor="#314f50",lw=.8)
    axs[1].set_yticks(nums,[scenarios[s] for s in c.scenario],fontsize=8.5)
    axs[1].invert_yaxis()
    axs[1].set(xlabel="Fraction of simulations favoring scDECODE over all three",
               title="Joint wins under simulated nulls and alternatives")
    cp=c.dropna(subset=["simultaneous_coverage"]).reset_index(drop=True)
    grid[1,0].scatter(cp.simultaneous_coverage,np.arange(len(cp)),color="#10635b",s=32)
    grid[1,0].hlines(np.arange(len(cp)),cp.coverage_lo,cp.coverage_hi,color="#10635b",lw=1)
    grid[1,0].axvline(.95,ls="--",lw=1,color="#874624")
    grid[1,0].set_yticks(np.arange(len(cp)),[scenarios[s] for s in cp.scenario],fontsize=8.5)
    grid[1,0].invert_yaxis()
    grid[1,0].set(xlim=(.55,1.01),xlabel="Fraction covering all true differences",title="Coverage against the 95% target")
    influence=read(root/"analysis/replication/donor_diagnostics/leave_one_donor_out.tsv")
    human=influence[influence.species.eq("human") & influence.status.eq("supported")]
    mouse=influence[influence.species.eq("mouse")]
    for j,r in comp.reset_index(drop=True).iterrows():
        vals=human["scDECODE_minus_"+r.comparator].dropna()
        grid[1,1].hlines(j,vals.min(),vals.max(),color="#69827c",lw=3)
        grid[1,1].scatter(r.difference,j,marker="D",color="#164f47",s=45,zorder=3)
    grid[1,1].axvline(0,color="#888",ls="--",lw=.9)
    grid[1,1].set_yticks(np.arange(len(comp)),comp.comparator)
    grid[1,1].set_ylim(len(comp)-.2,-.6)
    grid[1,1].set(xlabel="scDECODE minus comparator (Spearman correlation)",title="Influence of individual replication donors")
    keys=[Line2D([],[],marker="D",linewidth=0,color="#164f47",markersize=6,label="Full cohort"),
          Line2D([],[],linewidth=3,color="#69827c",label=f"Range over {len(human)} human deletions")]
    grid[1,1].legend(handles=keys,frameon=False,loc="lower right",fontsize=8)
    reference=read(out/"reference/common_reference_scores.tsv")
    human_weights=sorted(reference.human_reference_weight.unique())
    weights=", ".join(f"{w:.0%}" for w in human_weights)
    diff=(reference.score-reference.locked_score).abs().max()
    note(foot,f"Common control reference sensitivity. With human reference weights of {weights}, the largest absolute change in a pathway score was {diff:.2g}.\n"
         f"Mouse influence. {mouse.status.eq('supported').sum()} of {len(mouse)} single-mouse deletions retained the required three animals per arm.")
    fig.suptitle("Sensitivity and calibration",fontsize=16,fontweight="semibold")
    save_figure(fig,dest,"04_sensitivity")
    if through==4:
        return
    p=read(panels/"panels.tsv")
    pairs=read(panels/"paired_primary.tsv")
    fig,grid=plt.subplots(2,2,figsize=(11.4,7.5),layout="constrained")
    axs=grid[0]
    panel_labels={"CAMO":"CAMO-derived","singIST":"singIST-derived","design_only":"Design only"}
    for name in METHODS:
        z=p[p.method.eq(name)].sort_values("budget")
        if "E" in z:
            axs[0].plot(z.budget,z.E,"o-",label=panel_labels.get(name,name),color=COLORS[name],lw=1.7)
    if "E" in p:
        random=p[p.method.str.startswith("random_")].groupby("budget").E.quantile([.05,.95]).unstack()
        if len(random):
            axs[0].fill_between(random.index,random.iloc[:,0],random.iloc[:,1],alpha=.17,color="#999",label="Random 5th–95th percentile")
        base=p.E0.dropna() if "E0" in p else []
        if len(base):
            axs[0].axhline(base.iloc[0],color="#555",ls="--",label="Design only",lw=.9)
    axs[0].set(xlabel="Selectable genes",ylabel="Held-out squared error",title="Reporter reconstruction",xticks=[5,10,20])
    axs[0].legend(frameon=False,fontsize=8)
    forest(axs[1],pairs,"estimate","comparator","Comparator error minus scDECODE error")
    axs[1].set_yticks(range(len(pairs)),[panel_labels.get(x,x) for x in pairs.comparator])
    axs[1].set_title("Ten-gene comparison with descriptive intervals")
    coords_file=panels/"coordinates.tsv"
    if coords_file.stat().st_size>5:
        coords=read(coords_file)
        coords=coords[coords.method.eq("scDECODE")&coords.budget.eq(10)]
        for family,t in coords.groupby("family"):
            grid[1,0].scatter(t.observed,t.reconstructed,s=23,alpha=.7,label=family)
        values=coords[["observed","reconstructed"]].to_numpy().ravel()
        if len(values):
            grid[1,0].plot([values.min(),values.max()],[values.min(),values.max()],color="#999",ls="--",lw=.8)
            grid[1,0].legend(frameon=False,fontsize=8)
    grid[1,0].set(title="Ten-gene scDECODE reporter contrasts",xlabel="Measured on reporter aliquot",ylabel="Predicted from panel aliquot")
    support=read(panels/"state_support.tsv")
    support=support[support.split.eq("replication")]
    for j,((sp,arm),t) in enumerate(support.groupby(["species","condition"])):
        t=t.set_index("cell_type").sort_index()
        grid[1,1].bar(np.arange(len(t))+(j-1.5)*.17,t.eligible_donors,width=.16,label=sp+(" case" if arm else " control"))
    kinds=sorted(support.cell_type.unique())
    grid[1,1].set_xticks(range(len(kinds)),[TYPES.get(c,c) for c in kinds],fontsize=8)
    grid[1,1].set(ylabel="Independent donors",title="Paired aliquot support")
    grid[1,1].legend(frameon=False,fontsize=8)
    fig.suptitle("Prediction of unmeasured reporters",fontsize=16,fontweight="semibold")
    save_figure(fig,dest,"05_panels")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--through",choices=[1,4,5],type=int,default=5)
    p.add_argument("--cohorts-only",dest="through",action="store_const",const=1,default=argparse.SUPPRESS)
    args=p.parse_args()
    draw(args.root,args.through)
