#!/usr/bin/env python3
"""Recreate Yile Fig. 1's five-charge PES/RMSD panel for existing MH-1 data."""
from pathlib import Path
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from plot_atlas import plot_profile_ensemble

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1] / "projects" / "polar_benchmark"
SOURCE = PROJECT / "results/processed/relax_per_structure.csv"
OUT = ROOT / "figures"
CHARGES = (-3, -2, -1, 0, 1)
LABELS = {"-3": "$q=-3$", "-2": "$q=-2$", "-1": "$q=-1$", "0": "$q=0$", "1": "$q=+1$"}
BLUE = "#2F83B8"

def read_rows():
    with SOURCE.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))

def f(row, key):
    try: return float(row[key])
    except (KeyError, TypeError, ValueError): return math.nan

def render():
    rows = read_rows()
    if len(rows) != 65 or any(r["model"] != "MACE-MH-1" for r in rows):
        raise ValueError(f"Expected 65 MACE-MH-1 rows; got {len(rows)}")
    OUT.mkdir(parents=True, exist_ok=True)
    plot_rows = []
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.9), sharex=True, sharey=False)
    axes_flat = axes.ravel()
    palette = {"roles": {"MACE-MH-1": BLUE}, "categorical": [BLUE]}
    style = {
        "font_size": 11.5, "title_size": 13.3, "x_label_size": 12.2,
        "y_label_size": 12.2, "legend_size": 10.5, "panel_label_size": 14,
        "axes_linewidth": 1.15, "line_width": 2.1, "marker_size": 4.1,
        "marker_facecolor": "white", "marker_edge_width": 1.0,
        "xlim": (-65, 65), "xticks": (-60, -40, -20, 0, 20, 40, 60),
        "xticklabels": ("−60", "−40", "−20", "0", "20", "40", "60"),
        "tick_labels_bold": True, "tick_major_length": 4.5,
    }
    for idx, q in enumerate(CHARGES):
        ax = axes_flat[idx]
        group = [r for r in rows if int(r["charge"]) == q]
        group.sort(key=lambda r: int(r["distortion"].replace("D_", "")))
        xs = np.array([int(r["distortion"].replace("D_", "")) for r in group], float)
        mlip = np.array([f(r, "mlip_energy_eV") for r in group])
        dft = np.array([f(r, "dft_energy_eV") if r["dft_converged"] == "True" else math.nan for r in group])
        valid_dft = np.isfinite(dft)
        if not np.isfinite(mlip).all() or not valid_dft.any():
            raise ValueError(f"Non-finite model data or no DFT references for q={q}")
        mlip_rel = mlip - mlip.min()
        dft_rel = dft - np.nanmin(dft)
        success = np.array([f(r, "rmsd_all_A") <= .1 for r in group])
        for k, row in enumerate(group):
            plot_rows.append({
                "charge": q, "distortion_percent": int(xs[k]),
                "dft_converged": row["dft_converged"],
                "dft_excluded_reason": row["dft_excluded_reason"],
                "dft_relative_energy_eV": "" if not valid_dft[k] else f"{dft_rel[k]:.10g}",
                "mace_mh1_relative_energy_eV": f"{mlip_rel[k]:.10g}",
                "rmsd_all_A": row["rmsd_all_A"],
                "rmsd_local_A": row["rmsd_local_A"],
                "bfgs_converged": row["bfgs_converged"],
                "model_sha256": "a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47",
                "source_csv": "projects/polar_benchmark/results/processed/relax_per_structure.csv",
            })
        profiles = {"MACE-MH-1": {"x": xs, "mean": mlip_rel}}
        reference = {"x": xs[valid_dft], "y": dft_rel[valid_dft], "label": "DFT PBE+D3"}
        if valid_dft.all():
            artists = plot_profile_ensemble(
                ax, profiles, x=xs, reference=reference, palette=palette,
                style=style, title=f"$V_{{\\mathrm{{Sb}}(1)}}$ in Sb$_2$Se$_3$ ({LABELS[str(q)]})",
                xlabel="Bond distortion (%)" if idx >= 3 else None,
                ylabel="Relative energy (eV)" if idx % 3 == 0 else None,
                panel_label="abcde"[idx],
            )
        else:
            # Atlas primitive checks reference arrays for finite values and equal
            # length. Here one source DFT point is explicitly excluded, so retain
            # the same atlas line grammar for MH-1 and draw the 12-point DFT trace.
            artists = plot_profile_ensemble(
                ax, profiles, x=xs, palette=palette, style=style,
                title=f"$V_{{\\mathrm{{Sb}}(1)}}$ in Sb$_2$Se$_3$ ({LABELS[str(q)]})",
                xlabel="Bond distortion (%)" if idx >= 3 else None,
                ylabel="Relative energy (eV)" if idx % 3 == 0 else None,
                panel_label="abcde"[idx],
            )
            ax.plot(xs[valid_dft], dft_rel[valid_dft], color="#222222", lw=1.5,
                    ls=(0, (4, 2)), marker="D", markersize=4.0,
                    markerfacecolor="white", markeredgewidth=.8,
                    markeredgecolor="#222222", zorder=5)
        # Structural accuracy uses the same per-distortion, all-atom minimum-image RMSD as the source table.
        ax.scatter(xs[success], mlip_rel[success], s=29, marker="o", facecolors=BLUE,
                   edgecolors="white", linewidths=.65, zorder=7)
        ax.scatter(xs[~success], mlip_rel[~success], s=33, marker="X", color=BLUE,
                   linewidths=.6, zorder=7)
        ymax = max(float(np.nanmax(mlip_rel)), float(np.nanmax(dft_rel)))
        ax.set_ylim(-.08, max(.5, ymax * 1.12 + .04))
        ax.set_yticks(np.arange(0, ax.get_ylim()[1] + .001, .5 if ax.get_ylim()[1] > 1.3 else .25))
    axes_flat[5].axis("off")
    handles = [
        Line2D([], [], color="#222222", lw=1.5, ls=(0, (4, 2)), marker="D", markersize=4,
               markerfacecolor="white", label="DFT PBE+D3"),
        Line2D([], [], color=BLUE, lw=2.1, marker="o", markersize=4.1,
               markerfacecolor="white", label="MACE-MH-1 (PBE head)"),
        Line2D([], [], color=BLUE, lw=0, marker="o", markersize=6,
               markerfacecolor=BLUE, markeredgecolor="white", label="RMSD ≤ 0.1 Å"),
        Line2D([], [], color=BLUE, lw=0, marker="X", markersize=6,
               label="RMSD > 0.1 Å"),
    ]
    axes_flat[5].legend(handles=handles, loc="center left", frameon=False, fontsize=11,
                        handlelength=2.5, labelspacing=1.2)
    fig.subplots_adjust(left=.075, right=.99, bottom=.11, top=.91, wspace=.28, hspace=.34)
    stem = OUT / "yile_fig1_mh1_dft_profile"
    for ext, kw in (("png", {"dpi": 500}), ("pdf", {}), ("svg", {})):
        fig.savefig(stem.with_suffix(f".{ext}"), bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    with (OUT / "yile_fig1_mh1_dft_profile_data.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=plot_rows[0].keys(), lineterminator="\n")
        writer.writeheader(); writer.writerows(plot_rows)
    (OUT / "yile_fig1_mh1_dft_profile.caption.md").write_text(
        "Five charge-state bond-distortion profiles reconstructed from the local MACE-MH-1 relaxation results. "
        "For each charge, DFT and MLIP energies are independently shifted so their own minimum is zero. Circle/X markers "
        "denote per-distortion all-atom MIC RMSD ≤/ > 0.1 Å to the paired DFT-relaxed CONTCAR. The DFT references are "
        "PBE+D3; the model uses the omat_pbe head without dispersion, so the energy curves are diagnostic rather than "
        "a like-for-like functional comparison. All 65 BFGS relaxations converged. One q=+1, D_-60 DFT reference is "
        "excluded because the ionic run did not meet the convergence criterion; this point is omitted from the black curve. "
        "These are the only local full five-charge-state distortion/relaxation results found; no LES or POLAR relaxed profile "
        "is included. Raw per-structure source: projects/polar_benchmark/results/processed/relax_per_structure.csv; model "
        "SHA256: a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47."
    )
    print(stem)

if __name__ == "__main__": render()
