#!/usr/bin/env python3
"""Render Figure 1 profile comparisons and the complete RMSD success matrix."""
from pathlib import Path
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from plot_atlas import plot_profile_ensemble

HERE=Path(__file__).resolve().parent
TABLES=HERE/"tables"
FIG=HERE/"figures"
CHARGES=(-3,-2,-1,0,1)
BASE_FAMILIES=("MACE-MH-1","MACE-MPA-0-Medium","MACE-OMAT-0-Medium",
               "MACE-POLAR-1-M-zero-shot","MACE-POLAR-1-M-C1-finetuned")
LES_FAMILIES=("MACE-Q-categorical","MACELES-Q-categorical",
              "MACE-Q-continuous-LOCO","MACELES-Q-continuous-LOCO")
PALETTE={
 "MACE-MH-1":"#D94F45","MACE-MPA-0-Medium":"#E38B2C","MACE-OMAT-0-Medium":"#49A16C",
 "MACE-POLAR-1-M-zero-shot":"#2F83B8","MACE-POLAR-1-M-C1-finetuned":"#8F68B2",
 "MACE-Q-categorical":"#2F83B8","MACELES-Q-categorical":"#D85A45",
 "MACE-Q-continuous-LOCO":"#8066AA","MACELES-Q-continuous-LOCO":"#4C9E82",
}

def read(name):
    with (TABLES/name).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f,delimiter="\t" if name.endswith(".tsv") else ","))
def f(x):
    try:
        y=float(x);return y if math.isfinite(y) else None
    except (TypeError,ValueError):return None
def export(fig,stem):
    for ext,kw in (("png",{"dpi":500}),("pdf",{}),("svg",{})):
        fig.savefig(stem.with_suffix(f".{ext}"),bbox_inches="tight",facecolor="white",**kw)
    plt.close(fig)

def render_profile(families,stem,title_kind,caption):
    rows=read("YILE_FIG1_RELAXATION_PROFILE_MATRIX.csv")
    gs_rows=read("YILE_FIG1_GROUND_STATE_RMSD.csv")
    gs_by={}
    for r in gs_rows:
        if r["rmsd_success_le_0p1_A"] in ("True","False"):
            gs_by.setdefault((r["method_family"],int(r["charge"]),r["distortion"]),[]).append(r["rmsd_success_le_0p1_A"]=="True")
    plt.rcParams.update({"font.family":["Arial","DejaVu Sans"],"font.size":11.5})
    fig,axes=plt.subplots(2,3,figsize=(14.0,8.4),sharex=True)
    axflat=axes.ravel()
    style={"font_size":11.5,"title_size":13.2,"x_label_size":12.5,"y_label_size":12.5,
           "axes_linewidth":1.15,"line_width":2.0,"marker_size":4.3,"marker_facecolor":"white",
           "marker_edge_width":.9,"band_alpha":.18,"xlim":(-65,65),
           "xticks":(-60,-40,-20,0,20,40,60),"xticklabels":("−60","−40","−20","0","20","40","60"),
           "tick_labels_bold":True,"tick_major_length":4.5}
    for qi,q in enumerate(CHARGES):
        ax=axflat[qi]
        # The two mi3 special starts are preserved in the full point matrix and
        # included when choosing each model's q=-3 energy zero; line panels stay
        # on the shared 13-point D_-60..D_60 grid used for cross-charge comparison.
        subset=[r for r in rows if int(r["charge"])==q and r["distortion"].startswith("D_")]
        by={(r["method_family"],int(r["distortion_percent"])):r for r in subset}
        dft={int(r["distortion_percent"]):f(r["dft_relative_energy_eV"]) for r in subset}
        dx=np.array(sorted(x for x,y in dft.items() if y is not None),float)
        dy=np.array([dft[int(x)] for x in dx],float)
        ax.plot(dx,dy,color="#222222",lw=1.55,ls=(0,(4,2)),marker="D",markersize=4.0,
                markerfacecolor="white",markeredgewidth=.8,markeredgecolor="#222222",zorder=6,label="DFT PBE+D3")
        for fi,fam in enumerate(families):
            records=[by.get((fam,x)) for x in range(-60,61,10)]
            valid=[(x,r) for x,r in zip(range(-60,61,10),records) if r is not None and f(r["mlip_relative_energy_mean_eV"]) is not None]
            if not valid:continue
            xs=np.array([x for x,_ in valid],float)
            means=np.array([f(r["mlip_relative_energy_mean_eV"]) for _,r in valid],float)
            sds=np.array([f(r["mlip_relative_energy_sd_eV"]) or 0.0 for _,r in valid],float)
            label=fam
            plot_profile_ensemble(ax,{label:{"mean":means,"sd":sds}},x=xs,
                palette={"roles":{label:PALETTE[fam]},"categorical":[PALETTE[fam]]},style=style,
                title=(f"$V_{{\\mathrm{{Sb}}(1)}}$ in Sb$_2$Se$_3$ ($q={'0' if q==0 else f'{q:+d}'}$)" if fi==0 else None),
                xlabel="Bond distortion (%)" if qi>=3 else None,
                ylabel="Relative energy (eV)" if qi%3==0 else None,
                panel_label="bcdef"[qi] if fi==0 else None)
            # Structural accuracy markers: opacity of the filled circle is the
            # replicate success fraction; an X encodes the complementary rate.
            pass_x=[];pass_y=[];pass_alpha=[];fail_x=[];fail_y=[];fail_alpha=[]
            for x,r in valid:
                statuses=gs_by.get((fam,q,f"D_{x}"),[])
                frac=sum(statuses)/len(statuses) if statuses else None
                y=f(r["mlip_relative_energy_mean_eV"])
                if frac is None:continue
                if frac>0:
                    pass_x.append(x);pass_y.append(y);pass_alpha.append(frac)
                if frac<1:
                    fail_x.append(x);fail_y.append(y);fail_alpha.append(1-frac)
            if pass_x:
                ax.scatter(pass_x,pass_y,s=27,marker="o",c=PALETTE[fam],alpha=float(np.mean(pass_alpha)),
                           edgecolors="white",linewidths=.6,zorder=8)
            if fail_x:
                ax.scatter(fail_x,fail_y,s=29,marker="X",c=PALETTE[fam],alpha=float(np.mean(fail_alpha)),
                           linewidths=.5,zorder=8)
        ymax=max([0.3,*[float(y) for y in dy],*[f(r["mlip_relative_energy_mean_eV"]) or 0 for r in subset]])
        ymin=min([-.05,*[float(y) for y in dy],*[((f(r["mlip_relative_energy_mean_eV"]) or 0)-(f(r["mlip_relative_energy_sd_eV"]) or 0)) for r in subset]])
        ax.set_ylim(ymin-.04,ymax*1.12+.03)
        ax.set_yticks(np.arange(0,max(.5,ymax*1.1)+.001,.25 if ymax<1.4 else .5))
    axflat[5].axis("off")
    line_handles=[Line2D([],[],color=PALETTE[fam],lw=2,marker="o",markersize=4.3,markerfacecolor="white",label=fam) for fam in families]
    line_handles.insert(0,Line2D([],[],color="#222222",lw=1.55,ls=(0,(4,2)),marker="D",markersize=4,
                                 markerfacecolor="white",label="DFT PBE+D3"))
    line_handles.extend([Line2D([],[],color="#555555",lw=0,marker="o",markersize=5,markerfacecolor="#555555",label="RMSD ≤ 0.1 Å"),
                         Line2D([],[],color="#555555",lw=0,marker="X",markersize=5,label="RMSD > 0.1 Å")])
    axflat[5].legend(handles=line_handles,loc="center left",frameon=False,fontsize=10.4,labelspacing=.9,handlelength=2.2)
    fig.subplots_adjust(left=.075,right=.99,bottom=.10,top=.92,wspace=.30,hspace=.34)
    export(fig,FIG/stem)
    (FIG/f"{stem}.caption.md").write_text(caption,encoding="utf-8")

def render_success_matrix():
    rows=read("YILE_FIG1_RELAXATION_COVERAGE.tsv")
    families=list(dict.fromkeys(r["method_family"] for r in rows))
    fig,ax=plt.subplots(figsize=(9.2,max(4.4,.48*len(families))))
    values=np.full((len(families),len(CHARGES)),np.nan)
    annot=[["" for _ in CHARGES] for _ in families]
    for i,fam in enumerate(families):
        for j,q in enumerate(CHARGES):
            r=next((x for x in rows if x["method_family"]==fam and int(x["charge"])==q),None)
            if not r:continue
            n=int(r["n_paired_rmsd_valid"]);good=int(r["n_rmsd_success"])
            if n:values[i,j]=good/n
            annot[i][j]=f"{good}/{n}" if n else "—"
    cmap=plt.get_cmap("YlGnBu").copy();cmap.set_bad("#D9DDE2")
    image=ax.imshow(values,vmin=0,vmax=1,aspect="auto",cmap=cmap)
    ax.set_xticks(range(len(CHARGES)),("−3","−2","−1","0","+1"))
    ax.set_yticks(range(len(families)),families)
    ax.set_xlabel("Charge state $q$",fontsize=12.5,labelpad=8)
    ax.set_ylabel("Model family",fontsize=12.5,labelpad=8)
    ax.tick_params(axis="both",labelsize=10.5,length=4,width=1.1)
    for i in range(len(families)):
        for j in range(len(CHARGES)):
            val=values[i,j]
            color="white" if math.isfinite(val) and val<.35 else "#111111"
            ax.text(j,i,annot[i][j],ha="center",va="center",fontsize=10,color=color)
    for s in ax.spines.values():s.set_linewidth(1.15)
    cb=fig.colorbar(image,ax=ax,pad=.025);cb.set_label("Fraction with RMSD ≤ 0.1 Å",fontsize=11.5)
    fig.subplots_adjust(left=.30,right=.91,top=.98,bottom=.10)
    export(fig,FIG/"yile_fig1_rmsd_success_matrix")
    (FIG/"yile_fig1_rmsd_success_matrix.caption.md").write_text(
        "Per-charge fraction of valid paired relaxations whose all-atom minimum-image RMSD is ≤0.1 Å. Cell text is successes/valid DFT pairs; q=+1 has 12 valid pairs because D_-60 did not converge in DFT. Values average the available seed replicates at each point. C1 categorical and C1-fine-tuned Polar curves include the stated train/validation overlap; C2 LOCO rows exclude the evaluated charge from training and validation. This measures structural endpoint agreement, not energy accuracy or general model quality.",encoding="utf-8")

def render_ground_state_matrix():
    current=read("YILE_FIG1_GROUND_STATE_SUMMARY.csv")
    yile=read("../reference_inputs/yile_grid_study_summary.csv")
    def family(name):
        if "-LOCO-" in name:return name.split("-LOCO-")[0]+"-LOCO"
        return name.rsplit("-seed",1)[0] if "-seed" in name else name
    labels=["MACE-POLAR-1-M (FT Stage2)","MACE-POLAR-1-M (FT)","MACE-POLAR-1-M (pbc)",
            "MACE-MH-1 (Local)","MACE-MPA-0-Medium (Local)","MACE-OMAT-0-Medium (Local)"]
    data=[]
    for name in labels:
        data.append((f"Yile · {name}",{int(r["charge"]):f(r["rmsd_A"]) for r in yile if r["model_name"]==name},None))
    current_order=[("MACE-POLAR-1-M-zero-shot","POLAR-1-M zero-shot"),
                   ("MACE-POLAR-1-M-C1-finetuned","POLAR C1 fine-tuned"),
                   ("MACE-MH-1","MH-1"),("MACE-MPA-0-Medium","MPA-0-Medium"),
                   ("MACE-OMAT-0-Medium","OMAT-0-Medium"),
                   ("MACE-Q-categorical","MACE-Q categorical"),("MACELES-Q-categorical","MACELES-Q categorical"),
                   ("MACE-Q-continuous-LOCO","MACE-Q continuous LOCO"),("MACELES-Q-continuous-LOCO","MACELES-Q continuous LOCO")]
    for fam,label in current_order:
        values={};passes={}
        for q in CHARGES:
            g=[r for r in current if family(r["model_name"])==fam and int(r["charge"])==q and f(r["rmsd_to_dft_ground_state_A"]) is not None]
            if g:
                vals=[f(r["rmsd_to_dft_ground_state_A"]) for r in g]
                values[q]=float(np.mean(vals));passes[q]=all(v<=.1 for v in vals)
        data.append((f"Rockfish · {label}",values,passes))
    fig,ax=plt.subplots(figsize=(12.7,8.5))
    vals=[];xs=[];ys=[];markers=[]
    for i,(name,vmap,pmap) in enumerate(data):
        for j,q in enumerate(CHARGES):
            if q not in vmap:continue
            vals.append(vmap[q]);xs.append(j);ys.append(i)
            if pmap is None:
                # The upstream table stores per-point ground-state RMSD and its pass bit.
                match=next(r for r in yile if r["model_name"]==name.removeprefix("Yile · ") and int(r["charge"])==q)
                markers.append("o" if f(match["rmsd_A"]) is not None and f(match["rmsd_A"])<=.1 else "X")
            else:markers.append("o" if pmap[q] else "X")
    cmap=plt.get_cmap("viridis");norm=plt.Normalize(0,.5)
    for x,y,v,m in zip(xs,ys,vals,markers):
        ax.scatter(x,y,s=68,marker=m,c=[cmap(norm(v))],edgecolors="white" if m=="o" else "none",linewidths=.65,zorder=3)
    ax.set_xlim(-.55,4.55);ax.set_ylim(len(data)-.45,-.7)
    ax.set_xticks(range(5),("−3","−2","−1","0","+1"))
    ax.set_yticks(range(len(data)),[x[0] for x in data])
    ax.tick_params(axis="both",labelsize=9.6,length=4,width=1.1)
    ax.set_xlabel("Charge state $q$",fontsize=12.5,labelpad=8)
    ax.set_ylabel("Model / source",fontsize=12.5,labelpad=8)
    ax.text(-.08,1.025,"a",transform=ax.transAxes,fontsize=17,fontweight="bold",ha="right",va="bottom")
    ax.axhline(5.5,color="#777777",lw=.8,ls=(0,(2,2)))
    for s in ax.spines.values():s.set_linewidth(1.1)
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=ax,pad=.02)
    cb.set_label("RMSD to PBE+D3 ground-state geometry (Å)",fontsize=11.5)
    ax.legend(handles=[Line2D([],[],lw=0,marker="o",markersize=6,color="#444444",label="all available seeds ≤0.1 Å"),
                       Line2D([],[],lw=0,marker="X",markersize=6,color="#444444",label="at least one seed >0.1 Å")],
              loc="lower center",bbox_to_anchor=(.5,-.19),ncol=2,frameon=False,fontsize=10.2)
    fig.subplots_adjust(left=.36,right=.91,bottom=.15,top=.95)
    export(fig,FIG/"yile_fig1a_ground_state_rmsd")
    (FIG/"yile_fig1a_ground_state_rmsd.caption.md").write_text(
        "Ground-state structural RMSD panel. The first six rows reproduce Yile's upstream `grid_study_summary.csv`; remaining rows summarize this Rockfish campaign, using the minimum-energy converged structure over all 67 q=-3 starts or 13 starts for other charges. Color gives RMSD to the charge-specific PBE+D3 ground-state CONTCAR. For multi-seed families, the plotted value is mean RMSD; circles indicate all available seeds are ≤0.1 Å and X marks indicate at least one exceeds 0.1 Å. Gray gaps indicate no converged minimum-energy geometry. Yile's Polar FT, FT Stage2, and pbc rows are prior results; current Polar C1 fine-tuned is a different checkpoint.",encoding="utf-8")

def main():
    FIG.mkdir(parents=True,exist_ok=True)
    base_caption=("Five-charge-state distortion-relaxation profiles for V_Sb(1) in Sb2Se3. The line panels show the shared 13-point D_-60..D_60 grid. For q=-3, the separate Unperturbed and Rattled starts are retained in the point matrix and included when setting each model's energy zero; neither extra is drawn on the bond-distortion axis. Replicate bands are sample SD for two training seeds. Marker fill/opacity encodes RMSD success of each relaxed geometry against the global PBE+D3 ground-state CONTCAR for that charge (≤0.1 Å); X markers encode failure. The q=+1,D_-60 DFT reference is unconverged and omitted from the black trace; the matching MLIP relaxation remains in the point table but has no valid per-distortion DFT pair. The local C1 fine-tuned Polar checkpoint is a campaign checkpoint, not the original Yile Figure-1 FT checkpoint; it overlaps C1 training/validation data. MACE-POLAR-1 uses an all-electron-like atomic reference and has a different absolute energy zero from the PBE pseudopotential reference; within-composition relative energies are shown. Pointwise global-ground-state RMSDs and model ground-state summaries are in YILE_FIG1_GROUND_STATE_RMSD.csv and YILE_FIG1_GROUND_STATE_SUMMARY.csv; paired same-distortion RMSDs remain in YILE_FIG1_RELAXATION_POINT_MATRIX.csv.")
    render_profile(BASE_FAMILIES,"yile_fig1_full_baseline_profiles","baseline",base_caption)
    les_caption=("Charge-aware MACE/LES relaxation profiles on the five-charge × 13-distortion start grid. Categorical-Q models are C1 seed checkpoints with 45/65 Figure-1 labels in train and 10/65 in validation; interpret as training-overlap diagnostics. Continuous-Q models are C2 leave-one-charge-out checkpoints; each evaluated charge was absent from train and validation, while applying relaxations to all 13 starts extends beyond the frozen four-path C2 test subset. Curves show per-q energies shifted to each model's own minimum; shaded bands show two-seed sample SD. Structural markers use paired all-atom minimum-image RMSD ≤0.1 Å vs PBE+D3. Spin multiplicity uses the campaign's q→multiplicity convention, not a per-OUTCAR spin-state derivation. Full raw outputs and overlap labels are in YILE_FIG1_RELAXATION_POINT_MATRIX.csv.")
    render_profile(LES_FAMILIES,"yile_fig1_mace_les_charge_profiles","LES comparison",les_caption)
    render_success_matrix()
    render_ground_state_matrix()
    print(FIG)

if __name__=="__main__":main()
