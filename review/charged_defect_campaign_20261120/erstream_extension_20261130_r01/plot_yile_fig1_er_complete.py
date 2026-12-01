#!/usr/bin/env python3
"""Render a unified Yile + Rockfish all-charge, all-start profile atlas."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from plot_atlas import plot_profile_ensemble

ROOT = Path(__file__).resolve().parent
TABLE = ROOT / "tables/YILE_FIG1_ER_COMPLETE_POINT_MATRIX.csv"
OUT = ROOT / "figures/yile_fig1_er_complete_all_models"
CHARGES = (-3, -2, -1, 0, 1)

GROUPS = [
    {
        "title": "Yile published Figure 1",
        "source": "Yile reported Figure 1 data",
        "families": [
            "MACE-POLAR-1-M (FT Stage2)", "MACE-POLAR-1-M (FT)", "MACE-POLAR-1-M (pbc)",
            "MACE-MH-1", "MACE-MPA-0-Medium", "MACE-OMAT-0-Medium",
        ],
        "colors": ["#58B8C4", "#2F83B8", "#244A9B", "#E53935", "#F07836", "#D99A00"],
        "family_key": "model_family",
    },
    {
        "title": "Rockfish foundation and POLAR",
        "source": "Rockfish rerun",
        "families": [
            "MACE-MH-1", "MACE-MPA-0-Medium", "MACE-OMAT-0-Medium",
            "MACE-POLAR-1-M-zero-shot", "MACE-POLAR-1-M-C1-finetuned",
        ],
        "colors": ["#D94F45", "#E38B2C", "#49A16C", "#2F83B8", "#8F68B2"],
        "family_key": "model_family",
    },
    {
        "title": "Rockfish charge-aware MACE / LES",
        "source": "Rockfish rerun",
        "families": [
            "MACE-Q-categorical", "MACELES-Q-categorical",
            "MACE-Q-continuous-LOCO", "MACELES-Q-continuous-LOCO",
        ],
        "colors": ["#2F83B8", "#D85A45", "#8066AA", "#4C9E82"],
        "family_key": "model_family",
    },
    {
        "title": "Rockfish MACE-ER / DPA4C-ER",
        "source": "Rockfish rerun",
        "families": [
            "MACE-ER-T1-scratch", "MACE-ER-T2-scratch", "MACE-ER-OMAT-medium-FT",
            "DPA4C-ER-scratch",
        ],
        "colors": ["#2B6F9C", "#36A58B", "#D68C45", "#7857A6"],
        "family_key": "model_family",
    },
]


def read_rows() -> list[dict[str, str]]:
    with TABLE.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def number(value: str | None) -> float | None:
    if not value:
        return None
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def is_true(value: str | None) -> bool:
    return value is not None and value.lower() == "true"


def plot_group(ax, rows, group, q, panel, plot_style):
    # Keep bond distortions plus the q=-3 Unperturbed point at x=0. Rattled
    # remains in the point matrix but is not a bond-distortion coordinate.
    data = [r for r in rows if r["source"] == group["source"] and int(r["charge"]) == q
            and is_true(r["profile_plot_include"]) and number(r["model_relative_energy_eV"]) is not None]
    labels = sorted({r["distortion_label"] for r in data},
                    key=lambda label: (number(next(r["distortion_percent"] for r in data if r["distortion_label"] == label)), label))
    x = np.array([number(next(r["distortion_percent"] for r in data if r["distortion_label"] == label)) for label in labels], float)

    by_family = {}
    profiles = {}
    for family, color in zip(group["families"], group["colors"]):
        points = []
        for label in labels:
            vals = [number(r["model_relative_energy_eV"]) for r in data
                    if r["model_family"] == family and r["distortion_label"] == label]
            vals = [v for v in vals if v is not None]
            points.append(vals)
        if not any(points):
            continue
        means = np.array([float(np.mean(v)) if v else np.nan for v in points])
        sds = np.array([float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for v in points])
        profiles[family] = {"mean": means, "sd": sds}
        by_family[family] = (color, points)

    dft_source = "Yile reported Figure 1 data" if group["source"] == "Yile reported Figure 1 data" else "Rockfish rerun"
    dft_rows = [r for r in rows if r["source"] == dft_source and r["model_name"] == "DFT Reference"
                and int(r["charge"]) == q and is_true(r["profile_plot_include"])]
    if dft_source == "Rockfish rerun":
        # One unique local DFT reference is repeated across model rows. Keep one
        # value per start and omit the known unconverged q=+1,D_-60 reference.
        dedup = {}
        for r in rows:
            if r["source"] != dft_source or int(r["charge"]) != q or not is_true(r["profile_plot_include"]):
                continue
            if not is_true(r["dft_reference_converged"]):
                continue
            val = number(r["dft_relative_energy_eV"])
            if val is not None:
                dedup.setdefault(r["distortion_label"], (number(r["distortion_percent"]), val))
        dft_x = np.array([v[0] for _, v in sorted(dedup.items(), key=lambda it: (it[1][0], it[0]))], float)
        dft_y = np.array([v[1] for _, v in sorted(dedup.items(), key=lambda it: (it[1][0], it[0]))], float)
    else:
        dft_rows = [r for r in dft_rows if number(r["dft_relative_energy_eV"]) is None]
        # Upstream DFT energies are represented as the DFT Reference model row.
        raw_dft = [r for r in data if r["model_name"] == "DFT Reference"]
        raw_dft.sort(key=lambda r: (number(r["distortion_percent"]), r["distortion_label"]))
        dft_x = np.array([number(r["distortion_percent"]) for r in raw_dft], float)
        dft_y = np.array([number(r["model_relative_energy_eV"]) for r in raw_dft], float)

    if dft_x.size:
        ax.plot(dft_x, dft_y, color="#222222", linewidth=1.25, linestyle=(0, (4, 2)),
                marker="D", markersize=3.0, markerfacecolor="white", markeredgewidth=.65,
                label="DFT PBE+D3", zorder=5)
    first = True
    for family, color in zip(group["families"], group["colors"]):
        if family not in profiles:
            continue
        mean = profiles[family]["mean"]
        sd = profiles[family]["sd"]
        valid = np.isfinite(mean) & np.isfinite(sd)
        if not valid.any():
            continue
        plot_profile_ensemble(
            ax, {family: {"mean": mean[valid], "sd": sd[valid]}}, x=x[valid],
            series_order=[family], palette={"roles": {family: color}, "categorical": [color]},
            style=plot_style,
            title=f"$V_{{\\mathrm{{Sb}}(1)}}$ in Sb$_2$Se$_3$ ($q={'0' if q == 0 else f'{q:+d}'}$)" if first else None,
            xlabel="Bond distortion (%)" if first and panel // 5 == 3 else None,
            ylabel="Relative energy ΔE (eV)" if first and panel % 5 == 0 else None,
            panel_label=chr(ord("a") + panel) if first else None,
        )
        first = False

    # Reproduce the source marker semantics with the complete per-point RMSD
    # data; partial seed agreement is visible as separate success and failure marks.
    for family, (color, points) in by_family.items():
        good_x, good_y, bad_x, bad_y = [], [], [], []
        for i, label in enumerate(labels):
            if not points[i]:
                continue
            candidates = [r for r in data if r["model_family"] == family and r["distortion_label"] == label]
            for r in candidates:
                passed = is_true(r["global_ground_state_rmsd_success_le_0p1_A"])
                yval = number(r["model_relative_energy_eV"])
                if yval is None:
                    continue
                (good_x, good_y) if passed else (bad_x, bad_y)
                if passed:
                    good_x.append(x[i]); good_y.append(yval)
                else:
                    bad_x.append(x[i]); bad_y.append(yval)
        if good_x:
            ax.scatter(good_x, good_y, marker="o", s=16, c=color, edgecolors="white", linewidths=.35, zorder=7)
        if bad_x:
            ax.scatter(bad_x, bad_y, marker="X", s=17, c=color, linewidths=.35, zorder=7)


def main():
    rows = read_rows()
    if len(rows) != 1876:
        raise ValueError(f"expected merged 1876 rows, got {len(rows)}; build the ER extension matrix first")
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9.5})
    fig, axes = plt.subplots(4, 6, figsize=(23.2, 14.7), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1, 1.42]})
    style = {"font_size": 9.1, "title_size": 10.1, "x_label_size": 9.8, "y_label_size": 9.8,
             "axes_linewidth": .9, "line_width": 1.25, "marker_size": 2.8, "band_alpha": .13,
             "xlim": (-65, 65), "xticks": (-60, -30, 0, 30, 60),
             "xticklabels": ("−60", "−30", "0", "30", "60"), "tick_labels_bold": True,
             "tick_major_length": 3.2}
    for gi, group in enumerate(GROUPS):
        for qi, q in enumerate(CHARGES):
            plot_group(axes[gi, qi], rows, group, q, gi * 5 + qi, style)
        legend_ax = axes[gi, 5]
        legend_ax.axis("off")
        handles = [Line2D([], [], color="#222222", lw=1.3, ls=(0, (4, 2)), marker="D", markersize=3.2,
                          markerfacecolor="white", label="DFT PBE+D3")]
        handles += [Line2D([], [], color=c, lw=1.4, marker="o", markersize=3.0, markerfacecolor="white", label=f)
                    for f, c in zip(group["families"], group["colors"])]
        handles += [Line2D([], [], color="#555555", lw=0, marker="o", markersize=4, label="RMSD ≤ 0.1 Å"),
                    Line2D([], [], color="#555555", lw=0, marker="X", markersize=4, label="RMSD > 0.1 Å")]
        legend_ax.text(0.02, .98, group["title"], transform=legend_ax.transAxes,
                       ha="left", va="top", fontsize=11, fontweight="bold", wrap=True)
        legend_ax.legend(handles=handles, loc="center left", bbox_to_anchor=(0.0, .52),
                         frameon=False, fontsize=8.8, labelspacing=.75, handlelength=1.9)
    fig.subplots_adjust(left=.055, right=.99, top=.97, bottom=.065, wspace=.34, hspace=.36)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for ext, kwargs in (("png", {"dpi": 380}), ("pdf", {}), ("svg", {})):
        fig.savefig(OUT.with_suffix(f".{ext}"), bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)
    OUT.with_suffix(".caption.md").write_text(
        "Unified Figure 1 point atlas combining the pinned Yile upstream results with the completed Rockfish reruns. "
        "Rows separate published source models, current foundation/POLAR checkpoints, charge-aware MACE/MACELES models, "
        "and the newly trained MACE-ER and DPA4C-ER architectures; ERStream is the execution engine, not a separate potential family. "
        "columns are q=−3, −2, −1, 0, +1. Curves include every bond-distortion start, with q=−3 Unperturbed shown at x=0; "
        "Rattled remains in the complete point matrix and ground-state audit but is not a bond-distortion coordinate. "
        "Markers encode the published RMSD-to-global-DFT-ground-state threshold. Current Rockfish nonconverged relaxations "
        "remain in the matrix and are not removed from denominators. For q=+1,D_-60 the unconverged local DFT reference is "
        "omitted from Rockfish reference traces; upstream Yile curves preserve their reported DFT point. Shaded regions show "
        "sample SD across available seeds, not confidence intervals. See the per-point matrix and coverage table for exact values, "
        "checkpoint lineage, model overlap, convergence, and source status. The newly trained MACE-ER and DPA4C-ER models use "
        "the frozen primary C1 train/validation split; their full 67-start relaxation profiles overlap training/validation data and are not held-out "
        "relaxation scores. The OMAT-initialized arm is a foundation-to-ER fine-tune, not the compact paper T1/T2 architecture. "
        "DPA4C-ER uses the independent DeePMD DPA4C backbone with a learned charge head and PME. "
        "The DPA4C charge-spin descriptor embedding is disabled to match MACE-ER's total-charge-only conditioning.\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
