#!/usr/bin/env python3
"""Write the charge-resolved coverage audit and its publication-style matrix."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
Q = (-3, -2, -1, 0, 1)
TASKS = [
    "Five-q relative PES",
    "Force parity / errors",
    "Relaxation + RMSD",
    "Same-q fixed-cell eval",
    "Unseen-q transfer",
    "Density-level localization",
    "Finite-T MD",
]
MODELS = [
    "DFT reference", "MACE-MH-1", "MACE-MPA-0", "MACE-OMAT-0",
    "Yile MACE-POLAR FT Stage2", "Yile MACE-POLAR FT", "Yile MACE-POLAR pbc",
    "MACE-POLAR zero-shot", "MACE-POLAR fine-tuned",
    "MACE-Q categorical", "MACELES-Q categorical",
    "MACE-Q continuous", "MACELES-Q continuous",
]
# 0 missing, 1 partial, 2 complete for the named task, 3 DFT reference.
# The MH-1 PES and relaxation cells are partial only for q=+1: its DFT
# reference at D_-60 is unconverged and excluded; the other 64/65 are valid.
BASE = {
    "DFT reference": [3, 0, 3, 3, 0, 0, 0],
    "MACE-MH-1": [2, 0, 2, 0, 0, 0, 0],
    "MACE-MPA-0": [2, 0, 0, 0, 0, 0, 0],
    "MACE-OMAT-0": [2, 0, 0, 0, 0, 0, 0],
    "Yile MACE-POLAR FT Stage2": [2, 0, 2, 0, 0, 0, 0],
    "Yile MACE-POLAR FT": [2, 0, 2, 0, 0, 0, 0],
    "Yile MACE-POLAR pbc": [2, 0, 2, 0, 0, 0, 0],
    "MACE-POLAR zero-shot": [0, 1, 0, 1, 0, 0, 0],
    "MACE-POLAR fine-tuned": [0, 2, 0, 2, 0, 0, 0],
    "MACE-Q categorical": [0, 2, 0, 2, 0, 0, 0],
    "MACELES-Q categorical": [0, 2, 0, 2, 0, 0, 0],
    "MACE-Q continuous": [0, 2, 0, 0, 2, 0, 0],
    "MACELES-Q continuous": [0, 2, 0, 0, 2, 0, 0],
}
STATUS = {0: "Missing", 1: "Partial", 2: "Complete", 3: "DFT reference"}
NOTES = {
    "DFT reference": "PBE+D3 references: 66/67 converge when q=-3 Unperturbed/Rattled are included; q=+1 D_-60 is excluded for ionic nonconvergence.",
    "MACE-MH-1": "Rockfish: 67/67 BFGS starts converge, including q=-3 Unperturbed/Rattled; q=+1 has 12 valid DFT pairs. Model uses omat_pbe without D3 against PBE+D3 references.",
    "MACE-MPA-0": "Rockfish foundation checkpoint: same 67-start relaxation protocol; energies are normalized within each model and charge.",
    "MACE-OMAT-0": "Rockfish foundation checkpoint: same 67-start relaxation protocol; energies are normalized within each model and charge.",
    "Yile MACE-POLAR FT Stage2": "Published upstream 67-case profile and ground-state RMSD data; original checkpoint not included in the present Rockfish rerun.",
    "Yile MACE-POLAR FT": "Published upstream 67-case profile and ground-state RMSD data; original checkpoint not included in the present Rockfish rerun.",
    "Yile MACE-POLAR pbc": "Published upstream 67-case profile and ground-state RMSD data; original checkpoint not included in the present Rockfish rerun.",
    "MACE-POLAR zero-shot": "Rockfish 67-start relaxation evaluation; absolute energy reference differs from VASP PBE pseudopotential totals. Per-charge convergence and paired RMSD are in the point matrix.",
    "MACE-POLAR fine-tuned": "Local C1 seed-42 checkpoint, not Yile's original FT weights; 55/65 common-grid labels overlap C1 train/validation. Relaxation result is a training-overlap diagnostic.",
    "MACE-Q categorical": "C1 primary split, two seeds; 45/65 Figure-1 labels in train and 10/65 in validation. Relaxation result is a training-overlap diagnostic.",
    "MACELES-Q categorical": "C1 primary split, two seeds; 45/65 Figure-1 labels in train and 10/65 in validation. LES latent charges are not validated physical partial charges.",
    "MACE-Q continuous": "C2 leave-one-charge-out, two seeds; evaluated charge absent from train/validation. 13 common starts (15 for q=-3 including extras) extend beyond four predeclared test paths; q=+1 relaxations did not converge within 200 BFGS steps.",
    "MACELES-Q continuous": "C2 leave-one-charge-out, two seeds; evaluated charge absent from train/validation. 13 common starts (15 for q=-3 including extras) extend beyond four predeclared test paths; q=+1 relaxations did not converge within 200 BFGS steps.",
}

DISPLAY_TO_FAMILIES = {
    "MACE-MH-1": ("MACE-MH-1",),
    "MACE-MPA-0": ("MACE-MPA-0-Medium",),
    "MACE-OMAT-0": ("MACE-OMAT-0-Medium",),
    "MACE-POLAR zero-shot": ("MACE-POLAR-1-M-zero-shot",),
    "MACE-POLAR fine-tuned": ("MACE-POLAR-1-M-C1-finetuned",),
    "MACE-Q categorical": ("MACE-Q-categorical",),
    "MACELES-Q categorical": ("MACELES-Q-categorical",),
    "MACE-Q continuous": ("MACE-Q-continuous-LOCO",),
    "MACELES-Q continuous": ("MACELES-Q-continuous-LOCO",),
}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    coverage_path = ROOT / "yile_fig1_relax_20261125_r01" / "tables" / "YILE_FIG1_RELAXATION_COVERAGE.tsv"
    coverage = {}
    if coverage_path.is_file():
        with coverage_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                coverage.setdefault((row["method_family"], int(row["charge"])), []).append(row)
    rows = []
    for model in MODELS:
        for q in Q:
            for j, task in enumerate(TASKS):
                code = BASE[model][j]
                if j in (0, 2) and model in DISPLAY_TO_FAMILIES and coverage:
                    observed = [r for family in DISPLAY_TO_FAMILIES[model]
                                for r in coverage.get((family, q), [])]
                    if observed:
                        statuses = [r["coverage"] for r in observed]
                        code = 2 if all(s == "complete" for s in statuses) else 1
                        # A converged MLIP point cannot be paired at q=+1,D_-60.
                        if q == 1 and code == 2:
                            code = 1
                if model == "MACE-MH-1" and q == 1 and j in (0, 2):
                    code = 1
                if model == "DFT reference" and q == 1 and j in (0, 2):
                    code = 1
                rows.append({"model": model, "charge": q, "task_point": task,
                             "status": STATUS[code], "status_code": code,
                             "evidence_note": NOTES[model]})
    tsv = ROOT / "YILE_FIG1_FULL_COVERAGE.tsv"
    with tsv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)

    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11.5})
    # Aggregate over q: all-complete remains green; any mixed/partial charge
    # coverage becomes gold; DFT reference is blue only when all five q have it.
    lookup = {(row["model"], row["charge"], row["task_point"]): row["status_code"] for row in rows}
    agg = {}
    for model in MODELS:
        for task in TASKS:
            codes = [lookup[(model, q, task)] for q in Q]
            agg[(model, task)] = (codes[0] if len(set(codes)) == 1 else 1)
    mat = np.array([[agg[(m, task)] for task in TASKS] for m in MODELS])
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    cmap = ListedColormap(["#D9DDE2", "#E7B84B", "#39A8A0", "#3C78A8"])
    ax.imshow(mat, aspect="auto", cmap=cmap, norm=BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], 4))
    ax.set_xticks(range(len(TASKS)), TASKS, rotation=22, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(MODELS)), MODELS)
    ax.tick_params(axis="both", labelsize=10.5, length=4, width=1.1)
    ax.set_xlabel("Benchmark task", fontsize=12.5, labelpad=12)
    ax.set_ylabel("Model family", fontsize=12.5, labelpad=10)
    for spine in ax.spines.values(): spine.set_linewidth(1.2)
    for i, model in enumerate(MODELS):
        for j, task in enumerate(TASKS):
            code = mat[i, j]
            label = {0: "—", 1: "P", 2: "✓", 3: "DFT"}[code]
            ax.text(j, i, label, ha="center", va="center", fontsize=9.5,
                    color="#111111", fontweight="bold" if code in (2, 3) else "normal")
    ax.legend(handles=[Patch(color=cmap(i), label=l) for i, l in enumerate(
        ("Missing", "Partial", "Complete for named task", "DFT reference"))],
        loc="upper center", bbox_to_anchor=(.5, 1.16), ncol=4, frameon=False, fontsize=10.5)
    fig.subplots_adjust(left=.245, right=.99, top=.84, bottom=.27)
    for ext, kw in (("png", {"dpi": 500}), ("pdf", {}), ("svg", {})):
        fig.savefig(OUT / f"yile_fig1_coverage.{ext}", bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    (OUT / "yile_fig1_coverage.caption.md").write_text(
        "Evidence coverage against the five-charge PES / relaxation comparison and associated static-physics tasks. "
        "The heatmap summarizes each model across charge; the accompanying TSV retains all 455 model × charge × task rows. "
        "The Rockfish relaxation campaign covers 67 starts per applicable model (65 common distortion points plus q=-3 Unperturbed and Rattled); q=+1,D_-60 lacks a converged DFT reference. "
        "C1 categorical and fine-tuned rows overlap train/validation labels; C2 LOCO rows extend beyond their four-path frozen test subset, and q=+1 LOCO relaxations did not converge within 200 steps. "
        "MACE-POLAR and PBE pseudopotential totals use different absolute energy references, so only within-model relative energies are compared. Complete means complete for the explicitly named task and dataset scope; it does not imply transfer or physical validation beyond that scope."
    )
    print(tsv)

if __name__ == "__main__": main()
