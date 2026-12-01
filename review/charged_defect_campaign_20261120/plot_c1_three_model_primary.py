#!/usr/bin/env python3
"""Compare Q-MACE, Q-MACELES, and Polar FT on the identical C1 primary split (seed 42)."""
from pathlib import Path
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from plot_atlas import plot_profile_ensemble

ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "results/c1_split_audit/c1_split_metrics.csv"
POLAR = ROOT / "results/c1_polar_seed42/heldout/metrics.json"
MODELS = ("MACE-Q", "MACE-LES-Q", "MACE-POLAR-FT")
COLORS = {"MACE-Q":"#2F83B8","MACE-LES-Q":"#D85A45","MACE-POLAR-FT":"#58A889"}
CHARGES = (-3,-2,-1,0,1)

def load():
    with SPLITS.open(newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
    polar=json.loads(POLAR.read_text(encoding="utf-8"))
    if polar["training_seed"] != 42: raise ValueError("Polar metrics must be seed 42")
    return rows,polar

def series(rows,polar,metric,transform=None):
    result={}
    keys={"energy":"offset_corrected_energy_mae_eV","force":"force_component_rmse_eV_A","regret":"selection_regret_eV"}
    key=keys[metric]
    for model in MODELS:
        vals=[]
        for q in CHARGES:
            if model=="MACE-POLAR-FT":
                p=polar["metrics_by_charge"][str(q)]
                v=p["offset_corrected_energy_mae_eV"] if metric=="energy" else p["force_component_rmse_eV_A"] if metric=="force" else polar["heldout_minimum_selection"][str(q)]["selected_configuration_regret_eV"]
            else:
                rec=[r for r in rows if r["split"]=="primary" and r["seed"]=="42" and r["model"]==model and int(r["charge"])==q]
                if len(rec)!=1: raise ValueError(f"Expected one seed-42 row for {model}, q={q}; found {len(rec)}")
                v=float(rec[0][key])
            vals.append(float(v))
        if transform: vals=transform(vals)
        result[model]={"mean":vals,"sd":[0.0]*len(vals)}
    return result

def render(outdir):
    rows,polar=load()
    plt.rcParams.update({"font.family":["Arial","DejaVu Sans"],"font.size":11.5})
    fig,axes=plt.subplots(1,3,figsize=(12.2,3.8))
    qx=list(CHARGES)
    specs=[("energy","Energy MAE (eV)",(0,1.3),None),
           ("force","Force RMSE (eV Å$^{-1}$)",(0,.15),None),
           ("regret","$\\log_{10}$ selection regret (eV)",(-4.2,1.2),(-4,-3,-2,-1,0,1))]
    for i,(ax,(metric,ylabel,ylim,yticks)) in enumerate(zip(axes,specs)):
        transform=(lambda x: __import__("numpy").log10(__import__("numpy").maximum(x,1e-4))) if metric=="regret" else None
        values=series(rows,polar,metric,transform)
        plot_profile_ensemble(ax,values,x=qx,series_order=MODELS,
            palette={"roles":COLORS,"categorical":list(COLORS.values())},
            style={"xlim":(-3.25,1.25),"xticks":qx,"xticklabels":("−3","−2","−1","0","+1"),
                   "font_size":11.2,"x_label_size":12.1,"y_label_size":12.0,"tick_labels_bold":True,
                   "axes_linewidth":1.15,"line_width":2.0,"marker_size":4.7},
            panel_label="abc"[i],xlabel="charge state $q$",ylabel=ylabel)
        ax.set_ylim(*ylim)
        if yticks: ax.set_yticks(yticks)
        ax.set_title(("Energy transfer","Force transfer","Candidate selection")[i],fontsize=12.8,pad=8)
    legend_handles=[Line2D([],[],color=COLORS[m],lw=2.0,marker="o",markersize=4.7,
                           markerfacecolor="white",label=m) for m in MODELS]
    fig.legend(handles=legend_handles,loc="upper center",bbox_to_anchor=(.5,1.12),ncol=3,
               frameon=False,fontsize=10.8,handlelength=2.2)
    fig.subplots_adjust(left=.08,right=.99,bottom=.22,top=.78,wspace=.38)
    outdir.mkdir(parents=True,exist_ok=True)
    stem=outdir/"c1_three_model_primary_seed42"
    for ext,kw in (("png",{"dpi":500}),("pdf",{}),("svg",{})):
        fig.savefig(stem.with_suffix(f".{ext}"),bbox_inches="tight",facecolor="white",**kw)
    plt.close(fig)
    (outdir/"c1_three_model_primary_seed42.caption.md").write_text(
        "Same-charge, fixed-cell comparison of MACE-Q, MACE-LES-Q, and MACE-POLAR fine-tuned, all evaluated on the identical "
        "primary held-out set with training seed 42 (test SHA256 7a9070f1abe0506ebfa1a0dbc033cda8f8ccec246805ad3ef2a5af85654e6826). "
        "Energy MAE is corrected by the per-charge offset fitted on validation data only; force RMSE is per Cartesian component. "
        "Selection regret is log10(eV); exact zero is floored at 1e-4 eV for display. This is one seed / one fixed-cell split, "
        "not a general model ranking. Charge sums for Polar are validated, but no spatial charge-density localization has been tested. "
        "No curve here represents relaxed structures or unseen-charge transfer."
    )
    print(stem)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output-dir",type=Path,default=ROOT/"figures");a=p.parse_args();render(a.output_dir)
