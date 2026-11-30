#!/usr/bin/env python3
"""Re-render the upstream Yile Figure 1b-f profiles from its published CSV."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from plot_atlas import plot_profile_ensemble

HERE=Path(__file__).resolve().parent
SOURCE=HERE/"reference_inputs/yile_grid_study_all_distortions.csv"
OUT=HERE/"figures"
MODELS=["MACE-POLAR-1-M (FT Stage2)","MACE-POLAR-1-M (FT)","MACE-POLAR-1-M (pbc)",
        "MACE-MH-1 (Local)","MACE-MPA-0-Medium (Local)","MACE-OMAT-0-Medium (Local)"]
COLORS={
    "MACE-POLAR-1-M (FT Stage2)":plt.get_cmap("YlGnBu")(.45),
    "MACE-POLAR-1-M (FT)":plt.get_cmap("YlGnBu")(.685),
    "MACE-POLAR-1-M (pbc)":plt.get_cmap("YlGnBu")(.92),
    "MACE-MH-1 (Local)":"#d73027",
    "MACE-MPA-0-Medium (Local)":"#f46d43",
    "MACE-OMAT-0-Medium (Local)":"#e6ab02",
}
Q=(-3,-2,-1,0,1)
def read():
    with SOURCE.open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def main():
    OUT.mkdir(exist_ok=True)
    rows=read()
    plt.rcParams.update({"font.family":["Arial","DejaVu Sans"],"font.size":11.5})
    fig,axes=plt.subplots(2,3,figsize=(14.0,8.4),sharex=True)
    for i,q in enumerate(Q):
        ax=axes.ravel()[i]
        # Match the upstream script: Unperturbed has x=0 and is plotted alongside
        # the explicit 0% distortion; Rattled is assigned x=999 and omitted.
        sub=[r for r in rows if int(r["charge"])==q and
             (r["distortion_label"].startswith("Bond_Distortion_") or
              (q == -3 and r["distortion_label"] == "Unperturbed"))]
        sub.sort(key=lambda r:float(r["distortion_percent"]))
        dft=[r for r in sub if r["model_name"]=="DFT Reference"]
        xs=np.array([float(r["distortion_percent"]) for r in dft])
        ref={"x":xs,"y":np.array([float(r["rel_energy_eV"]) for r in dft]),"label":"DFT Reference"}
        profiles={};by_model={}
        for name in MODELS:
            g=[r for r in sub if r["model_name"]==name]
            g.sort(key=lambda r:float(r["distortion_percent"]))
            x=np.array([float(r["distortion_percent"]) for r in g])
            y=np.array([float(r["rel_energy_eV"]) for r in g])
            profiles[name]={"mean":y,"sd":np.zeros_like(y)}
            by_model[name]=g
        plot_profile_ensemble(ax,profiles,x=xs,reference=ref,
            title=f"$V_{{\\mathrm{{Sb}}(1)}}$ in Sb$_2$Se$_3$ ($q={'0' if q==0 else f'{q:+d}'}$)",
            xlabel="Bond distortion (%)" if i>=3 else None,
            ylabel="Relative energy ΔE (eV)" if i%3==0 else None,
            panel_label="bcdef"[i],
            palette={"roles":{k:COLORS[k] for k in MODELS},"categorical":[COLORS[k] for k in MODELS]},
            style={"font_size":11.2,"title_size":12.4,"x_label_size":12.0,"y_label_size":12.0,
                   "axes_linewidth":1.1,"line_width":1.7,"marker_size":3.8,"band_alpha":0,
                   "xlim":(-65,65),"xticks":(-60,-40,-20,0,20,40,60),
                   "xticklabels":("−60","−40","−20","0","20","40","60"),"tick_labels_bold":True})
        # The upstream threshold uses each relaxed geometry's RMSD to the global DFT ground state.
        for name,g in by_model.items():
            ok=[r for r in g if r["within_threshold"].strip().lower()=="true"]
            bad=[r for r in g if r["within_threshold"].strip().lower()!="true"]
            if ok:
                ax.scatter([float(r["distortion_percent"]) for r in ok],[float(r["rel_energy_eV"]) for r in ok],
                           s=22,marker="o",c=[COLORS[name]],edgecolors="black",linewidths=.35,zorder=8)
            if bad:
                ax.scatter([float(r["distortion_percent"]) for r in bad],[float(r["rel_energy_eV"]) for r in bad],
                           s=23,marker="X",c=[COLORS[name]],edgecolors="black",linewidths=.3,zorder=8)
        vals=[float(r["rel_energy_eV"]) for r in sub]
        ax.set_ylim(min(-.05,min(vals)-.04),max(vals)*1.08+.04)
        ax.axhline(0,color="#888888",lw=.7,ls=(0,(2,2)),zorder=0)
    axes.ravel()[5].axis("off")
    handles=[Line2D([],[],color="#222222",lw=1.7,ls=(0,(4,2)),marker="D",markersize=3.8,
                    markerfacecolor="white",label="DFT Reference")]
    handles += [Line2D([],[],color=COLORS[n],lw=1.7,marker="o",markersize=3.8,markerfacecolor="white",label=n) for n in MODELS]
    handles += [Line2D([],[],color="#555555",lw=0,marker="o",markersize=5,label="RMSD ≤ 0.1 Å"),
                Line2D([],[],color="#555555",lw=0,marker="X",markersize=5,label="RMSD > 0.1 Å")]
    axes.ravel()[5].legend(handles=handles,loc="center left",frameon=False,fontsize=9.6,labelspacing=.75,handlelength=2.0)
    fig.subplots_adjust(left=.075,right=.99,bottom=.10,top=.92,wspace=.30,hspace=.34)
    stem=OUT/"yile_fig1_published_profiles"
    for ext,kw in (("png",{"dpi":500}),("pdf",{}),("svg",{})):
        fig.savefig(stem.with_suffix("."+ext),bbox_inches="tight",facecolor="white",**kw)
    plt.close(fig)
    (OUT/(stem.name+".caption.md")).write_text(
        "Yile upstream Figure 1b–f profile data re-rendered from the repository CSV at commit fe3ca5115e28c34ae2a380be7f7830547bf6adb9. Curves use the published relative energies and model lineup; circles/X mark RMSD to the global DFT ground-state geometry ≤/>0.1 Å. For q=−3, the Unperturbed start is plotted at x=0 alongside the explicit 0% distortion; Rattled is excluded from the distortion axis but remains part of the source ground-state/energy-zero data. The source includes the q=+1,D_-60 DFT energy, although the local OUTCAR audit marks that ionic relaxation as unconverged; see the rerun comparison and point matrix for the conservative current mask.",encoding="utf-8")
    print(stem)
if __name__=="__main__":main()
