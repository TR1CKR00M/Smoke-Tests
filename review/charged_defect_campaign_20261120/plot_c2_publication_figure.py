#!/usr/bin/env python3
"""Render a publication-style summary of the completed C2 charge-transfer matrix."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_atlas import plot_profile_ensemble

ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "results/c1_charge_transfer/summary/charge_transfer_metrics.csv"
Q_ORDER = (-3, -2, -1, 0, 1)
FAMILIES = ("MACE-Q-continuous", "MACELES-Q-continuous")
COLORS = {FAMILIES[0]: "#2F83B8", FAMILIES[1]: "#D85A45"}


def load_rows():
    with SUMMARY.open(newline="") as f:
        return list(csv.DictReader(f))


def profile(rows, metric, transform=None):
    result = {}
    for family in FAMILIES:
        values = []
        for q in Q_ORDER:
            group = [r for r in rows if int(r["charge"]) == q and r["family"] == family]
            vals = np.array([float(r[metric]) for r in group])
            if transform:
                vals = transform(vals)
            values.append(vals)
        mean = np.array([float(v.mean()) for v in values])
        sd = np.array([float(v.std(ddof=1)) if len(v) > 1 else 0.0 for v in values])
        result[family] = {"mean": mean, "sd": sd}
    return result


def render(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    if len(rows) != 20:
        raise ValueError(f"expected 20 per-model/per-charge rows, got {len(rows)}")
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11.5})
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.55), constrained_layout=False)
    specs = [
        ("within_charge_energy_spearman", None, "Spearman $\\rho$", (-1.0, 1.05), (-1, -0.5, 0, 0.5, 1)),
        ("force_component_rmse_eV_A", None, "Force RMSE (eV Å$^{-1}$)", (0, None), None),
        ("whole_test_selection_regret_eV", lambda x: np.log10(np.maximum(x, 1e-4)), "$\\log_{10}$ selection regret (eV)", (-4.2, 1.4), (-4, -3, -2, -1, 0, 1)),
    ]
    qx = np.array(Q_ORDER, dtype=float)
    for i, (ax, (metric, transform, ylabel, ylim, yticks)) in enumerate(zip(axes, specs)):
        data = profile(rows, metric, transform)
        plot_profile_ensemble(
            ax, data, x=qx, series_order=FAMILIES,
            # plot_atlas resolves a mapping palette through both role and
            # categorical fields; supply both so colors do not fall back grey.
            palette={"roles": COLORS, "categorical": list(COLORS.values())},
            style={
                "xlim": (-3.25, 1.25), "xticks": qx, "xticklabels": ("−3", "−2", "−1", "0", "+1"),
                "tick_labels_bold": True, "font_size": 11.5, "x_label_size": 12.5,
                "y_label_size": 12.5, "axes_linewidth": 1.2, "line_width": 2.2,
                "marker_size": 5.0, "band_alpha": 0.18,
            },
            panel_label="abc"[i], xlabel="held-out charge state", ylabel=ylabel,
        )
        ax.set_ylim(*ylim)
        if yticks:
            ax.set_yticks(yticks)
        ax.set_title(("Ranking", "Force transfer", "Candidate selection")[i], fontsize=13, pad=8)
    handles = [Line2D([], [], color=COLORS[f], lw=2.2, marker="o", markersize=5,
                      markerfacecolor="white", markeredgewidth=1, label=f) for f in FAMILIES]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.08), fontsize=11.5, handlelength=2.2, columnspacing=1.8)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.22, top=0.79, wspace=0.38)
    stem = outdir / "c2_charge_transfer_summary"
    for ext, kwargs in (("png", {"dpi": 500}), ("pdf", {}), ("svg", {})):
        fig.savefig(stem.with_suffix(f".{ext}"), bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)
    (outdir / "c2_charge_transfer_summary.caption.md").write_text(
        "C2 continuous-charge leave-one-charge-out transfer for V_Sb1 in the frozen 59-atom Sb2Se3 PBE+D3 cell. "
        "Points are means across two training seeds; bands show sample SD (n=2), not a population confidence interval. "
        "Each held-out charge has four distortion trajectories from two frozen splits. The test transfers joint charge/spin "
        "pairs because spin multiplicity is fixed by charge in this dataset. Selection regret is displayed as log10(eV), "
        "with exact zero values floored at 1e-4 eV for display only. These fixed-cell results do not establish formation-energy, "
        "defect-type, size-transfer, structural-relaxation, or physical long-range-electrostatics accuracy.\n"
    )
    return stem


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    print(render(parser.parse_args().output_dir))
