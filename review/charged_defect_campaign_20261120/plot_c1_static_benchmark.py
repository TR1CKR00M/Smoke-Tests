#!/usr/bin/env python3
"""Render charge-resolved C1 static metrics with split sensitivity shown separately."""
from pathlib import Path
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from plot_atlas import plot_profile_ensemble

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "results/c1_split_audit/c1_split_metrics.csv"
FAMILIES = ("MACE-Q", "MACE-LES-Q")
COLORS = {"MACE-Q": "#2F83B8", "MACE-LES-Q": "#D85A45"}
Q = (-3, -2, -1, 0, 1)

def load():
    with INPUT.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def aggregate(rows, split, metric):
    result = {}
    for model in FAMILIES:
        means, sds = [], []
        for q in Q:
            vals = [float(r[metric]) for r in rows if r["split"] == split and r["model"] == model and int(r["charge"]) == q]
            if not vals: raise ValueError(f"No {split}/{model}/q={q}/{metric} data")
            vals = np.asarray(vals)
            means.append(float(vals.mean()))
            sds.append(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)
        result[model] = {"mean": np.array(means), "sd": np.array(sds)}
    return result

def render(outdir):
    rows = load()
    if len(rows) != 40:
        raise ValueError(f"Expected 40 C1 rows (2 models × 5 q × 2 seeds × 2 splits), got {len(rows)}")
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11.5})
    fig, axes = plt.subplots(1, 3, figsize=(12.1, 3.8))
    qx = np.array(Q, float)
    specs = [
        ("offset_corrected_energy_mae_eV", "Energy MAE (eV)", (0, None), None),
        ("force_component_rmse_eV_A", "Force RMSE (eV Å$^{-1}$)", (0, None), None),
        ("selection_regret_eV", "$\\log_{10}$ selection regret (eV)", (-4.2, 1.2), (-4, -3, -2, -1, 0, 1)),
    ]
    # The source used a stable C1 column name except that an older table can
    # call it whole_test_selection_regret_eV; accept either, but never mix.
    metric_names = set(rows[0])
    regret_key = "selection_regret_eV" if "selection_regret_eV" in metric_names else "whole_test_selection_regret_eV"
    for i, (ax, (metric, ylabel, ylim, yticks)) in enumerate(zip(axes, specs)):
        if metric == "selection_regret_eV": metric = regret_key
        if metric == regret_key:
            transform = lambda x: np.log10(np.maximum(x, 1e-4))
        else:
            transform = None
        primary = aggregate(rows, "primary", metric)
        if transform:
            for model in FAMILIES:
                v = np.array([float(r[metric]) for r in rows if r["split"] == "primary" and r["model"] == model])
                # Keep pointwise pairing by charge when transforming.
                means=[]; sds=[]
                for q in Q:
                    a=np.array([float(r[metric]) for r in rows if r["split"] == "primary" and r["model"] == model and int(r["charge"]) == q])
                    z=transform(a); means.append(z.mean()); sds.append(z.std(ddof=1))
                primary[model]={"mean":np.array(means),"sd":np.array(sds)}
        plot_profile_ensemble(
            ax, primary, x=qx, series_order=FAMILIES,
            palette={"roles": COLORS, "categorical": list(COLORS.values())},
            style={"xlim":(-3.25,1.25),"xticks":qx,"xticklabels":("−3","−2","−1","0","+1"),
                   "font_size":11.2,"x_label_size":12.1,"y_label_size":12.0,
                   "tick_labels_bold":True,"axes_linewidth":1.15,"line_width":2.0,
                   "marker_size":4.7,"band_alpha":.17},
            panel_label="abc"[i], xlabel="charge state $q$", ylabel=ylabel,
        )
        for model in FAMILIES:
            means=[]; sds=[]
            for q in Q:
                z=[float(r[metric]) for r in rows if r["split"] == "split2" and r["model"] == model and int(r["charge"]) == q]
                if len(z)!=2: raise ValueError(f"Expected two split2 seeds for {model}, q={q}; got {len(z)}")
                z=np.asarray(z)
                if transform: z=transform(z)
                means.append(float(z.mean())); sds.append(float(z.std(ddof=1)))
            vals=np.asarray(means); spread=np.asarray(sds)
            ax.fill_between(qx,vals-spread,vals+spread,color=COLORS[model],alpha=.10,lw=0,zorder=1)
            ax.plot(qx,vals,color=COLORS[model],lw=1.55,ls=(0,(3,2)),marker="D",markersize=4.1,
                    markerfacecolor="white",markeredgewidth=.9,zorder=6)
        ax.set_ylim(*ylim)
        if yticks: ax.set_yticks(yticks)
        ax.set_title(("Energy transfer", "Force transfer", "Candidate selection")[i],fontsize=12.8,pad=8)
    handles=[]
    for model in FAMILIES:
        handles.extend([
            Line2D([],[],color=COLORS[model],lw=2.0,marker="o",markersize=4.7,markerfacecolor="white",label=f"{model} · primary"),
            Line2D([],[],color=COLORS[model],lw=1.55,ls=(0,(3,2)),marker="D",markersize=4.1,markerfacecolor="white",label=f"{model} · split 2"),
        ])
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,1.12),ncol=2,frameon=False,
               fontsize=10.5,handlelength=2.2,columnspacing=1.4,labelspacing=.7)
    fig.subplots_adjust(left=.08,right=.99,bottom=.22,top=.78,wspace=.38)
    outdir.mkdir(parents=True,exist_ok=True)
    stem=outdir/"c1_static_benchmark"
    for ext,kw in (("png",{"dpi":500}),("pdf",{}),("svg",{})):
        fig.savefig(stem.with_suffix(f".{ext}"),bbox_inches="tight",facecolor="white",**kw)
    plt.close(fig)
    (outdir/"c1_static_benchmark.caption.md").write_text(
        "C1 fixed-cell same-charge evaluation of MACE-Q and MACE-LES-Q on V_Sb1/Sb2Se3. Primary-split points are means "
        "across two training seeds with sample-SD bands (n=2); dashed diamonds and lighter bands show the independent second "
        "split, also averaged across two seeds with sample-SD bands (n=2). Energy errors are offset-corrected MAE. Force RMSE is per Cartesian component. "
        "Selection regret is log10(eV), with exact zeros floored at 1e-4 eV for display. Test subsets are same-charge held-out "
        "structures, not unseen-charge transfer. This fixed-cell comparison does not establish physical charge localization, "
        "long-range electrostatic learning, or structural-relaxation accuracy. Source: results/c1_split_audit/c1_split_metrics.csv."
    )
    print(stem)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output-dir",type=Path,default=ROOT/"figures")
    args=parser.parse_args();render(args.output_dir)
