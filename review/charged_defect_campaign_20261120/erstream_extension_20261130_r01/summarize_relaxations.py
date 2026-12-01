#!/usr/bin/env python3
"""Summarize all current Rockfish per-start relaxations from the joined matrix."""
from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
INPUT = TABLES / "YILE_FIG1_ER_COMPLETE_POINT_MATRIX.csv"


def read_rows():
    with INPUT.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def truth(value):
    return str(value).lower() == "true"


def write(path, rows):
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def average(values):
    return sum(values) / len(values) if values else None


def sample_sd(values):
    if len(values) < 2:
        return 0.0 if values else None
    mean = average(values)
    return math.sqrt(sum((x - mean) ** 2 for x in values) / (len(values) - 1))


def main():
    rows = [r for r in read_rows() if r["source"] == "Rockfish rerun" and r["model_name"] != "DFT Reference"]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["model_name"]].append(row)

    model_summary = []
    for name, group in sorted(grouped.items()):
        attempted = [r for r in group if truth(r["relaxation_attempted"])]
        converged = [r for r in attempted if truth(r["relaxation_converged"])]
        valid_pairs = [r for r in converged if truth(r["same_distortion_rmsd_valid"])]
        rmsd = [number(r["rmsd_to_same_distortion_dft_A"]) for r in valid_pairs]
        rmsd = [x for x in rmsd if x is not None]
        global_available = [r for r in converged if number(r["rmsd_to_global_dft_ground_state_A"]) is not None]
        global_success = [r for r in global_available if truth(r["global_ground_state_rmsd_success_le_0p1_A"])]
        steps = [number(r["relaxation_steps"]) for r in converged]
        steps = [int(x) for x in steps if x is not None]

        regret_by_q = []
        for q in sorted({r["charge"] for r in group}, key=int):
            qrows = [r for r in group if r["charge"] == q]
            eligible = [r for r in qrows if truth(r["relaxation_converged"])
                        and truth(r["dft_reference_converged"])
                        and number(r["model_energy_eV"]) is not None
                        and number(r["dft_energy_eV"]) is not None]
            dft_values = [number(r["dft_energy_eV"]) for r in eligible]
            if eligible and dft_values:
                model_pick = min(eligible, key=lambda r: number(r["model_energy_eV"]))
                regret_by_q.append({
                    "charge": int(q),
                    "regret_eV": max(0.0, number(model_pick["dft_energy_eV"]) - min(dft_values)),
                    "selected_distortion": model_pick["distortion_label"],
                })

        hashes = sorted({r["model_sha256"] for r in group if r["model_sha256"]})
        families = sorted({r["model_family"] for r in group})
        model_summary.append({
            "model_name": name,
            "model_family": families[0] if len(families) == 1 else ";".join(families),
            "seed": group[0]["seed"],
            "model_sha256": hashes[0] if len(hashes) == 1 else ";".join(hashes),
            "expected_starts": len(group),
            "attempted_relaxations": len(attempted),
            "converged_relaxations": len(converged),
            "valid_same_distortion_dft_pairs": len(valid_pairs),
            "global_dft_gs_rmsd_available": len(global_available),
            "global_dft_gs_rmsd_successes_le_0p1_A": len(global_success),
            "global_dft_gs_success_fraction": len(global_success) / len(global_available) if global_available else None,
            "same_distortion_rmsd_mean_A": average(rmsd),
            "same_distortion_rmsd_median_A": statistics.median(rmsd) if rmsd else None,
            "mean_converged_bfgs_steps": average(steps),
            "valid_charge_regrets": len(regret_by_q),
            "mean_relaxed_candidate_regret_eV": average([x["regret_eV"] for x in regret_by_q]),
            "charge_regrets_json": __import__("json").dumps(regret_by_q, separators=(",", ":")),
            "training_overlap": group[0]["training_overlap"],
        })

    family_summary = []
    by_family = defaultdict(list)
    for row in model_summary:
        by_family[row["model_family"]].append(row)
    metrics = ("converged_relaxations", "valid_same_distortion_dft_pairs",
               "global_dft_gs_rmsd_successes_le_0p1_A", "global_dft_gs_success_fraction",
               "same_distortion_rmsd_mean_A",
               "mean_relaxed_candidate_regret_eV")
    for family, items in sorted(by_family.items()):
        record = {"model_family": family, "n_checkpoints": len(items),
                  "model_names": ";".join(r["model_name"] for r in items)}
        for metric in metrics:
            vals = [float(r[metric]) for r in items if r.get(metric) is not None]
            record[f"{metric}_mean"] = average(vals)
            record[f"{metric}_sd"] = sample_sd(vals)
        family_summary.append(record)

    write(TABLES / "RELAXATION_ARCHITECTURE_MODEL_SUMMARY.csv", model_summary)
    write(TABLES / "RELAXATION_ARCHITECTURE_FAMILY_SUMMARY.csv", family_summary)
    print(f"models={len(model_summary)}; family_groups={len(family_summary)}; source=Rockfish rerun")


if __name__ == "__main__":
    main()
