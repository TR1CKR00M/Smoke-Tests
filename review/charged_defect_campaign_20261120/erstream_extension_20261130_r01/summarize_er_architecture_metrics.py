#!/usr/bin/env python3
"""Summarize primary-C1 held-out metrics across charge-aware architectures."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
RESULTS = HERE / "results"
OUT = HERE / "tables"

BASELINES = [
    ("MACE-MH-1-zero-shot", 0, "foundation zero-shot", "6.44M-parameter, 2-layer MACE multi-head foundation; no learned charge/PME",
     CAMPAIGN / "erstream_extension_20261130_r01/results/foundation_c1_seed0/MACE-MH-1-zero-shot/heldout/metrics.json"),
    ("MACE-MPA-0-Medium-zero-shot", 0, "foundation zero-shot", "9.06M-parameter, 2-layer MACE foundation; no learned charge/PME",
     CAMPAIGN / "erstream_extension_20261130_r01/results/foundation_c1_seed0/MACE-MPA-0-Medium-zero-shot/heldout/metrics.json"),
    ("MACE-OMAT-0-Medium-zero-shot", 0, "foundation zero-shot", "9.06M-parameter, 2-layer MACE foundation; also initializes the MACE-ER FT arm",
     CAMPAIGN / "erstream_extension_20261130_r01/results/foundation_c1_seed0/MACE-OMAT-0-Medium-zero-shot/heldout/metrics.json"),
    ("MACE-POLAR-1-M-zero-shot", 0, "foundation zero-shot", "15.24M-parameter PolarMACE with field/multipole features and charge constraint",
     CAMPAIGN / "erstream_extension_20261130_r01/results/foundation_c1_seed0/MACE-POLAR-1-M-zero-shot/heldout/metrics.json"),
    ("MACE-Q-categorical", 42, "scratch", "MACE energy/force + categorical total-Q embedding",
     CAMPAIGN / "results/c1_seed42/mace_q_metrics.json"),
    ("MACELES-Q-categorical", 42, "scratch", "MACELES energy/force + categorical total-Q embedding",
     CAMPAIGN / "results/c1_seed42/maceles_q_metrics.json"),
    ("MACE-Q-categorical", 43, "scratch", "MACE energy/force + categorical total-Q embedding",
     CAMPAIGN / "results/c1_seed43/mace_q/heldout/metrics.json"),
    ("MACELES-Q-categorical", 43, "scratch", "MACELES energy/force + categorical total-Q embedding",
     CAMPAIGN / "results/c1_seed43/maceles_q/heldout/metrics.json"),
    ("MACE-Q-readout", 42, "scratch/readout ablation", "MACE with direct charge readout",
     CAMPAIGN / "results/c1_readout_seed42/mace_q/heldout/metrics.json"),
    ("MACELES-Q-readout", 42, "scratch/readout ablation", "MACELES with direct charge readout",
     CAMPAIGN / "results/c1_readout_seed42/maceles_q/heldout/metrics.json"),
    ("MACE-POLAR-1-M-C1-finetuned", 42, "POLAR foundation fine-tune", "PolarMACE, charge-constrained, field/multipole features",
     CAMPAIGN / "results/c1_polar_seed42/heldout/metrics.json"),
]
NEW_MODELS = [
    ("MACE-ER-T1-scratch", 42, "scratch", "MACE-ER, 1 interaction, 32 channels, 6 Å"),
    ("MACE-ER-T1-scratch", 43, "scratch", "MACE-ER, 1 interaction, 32 channels, 6 Å"),
    ("MACE-ER-T2-scratch", 42, "scratch", "MACE-ER, 2 interactions, 32 channels, 4 Å per hop"),
    ("MACE-ER-T2-scratch", 43, "scratch", "MACE-ER, 2 interactions, 32 channels, 4 Å per hop"),
    ("MACE-ER-OMAT-medium-FT", 42, "OMAT-0-Medium foundation fine-tune", "MACE-ER, OMAT medium initialization + learned charge head"),
    ("MACE-ER-OMAT-medium-FT", 43, "OMAT-0-Medium foundation fine-tune", "MACE-ER, OMAT medium initialization + learned charge head"),
    ("DPA4C-ER-scratch", 42, "scratch", "DeePMD DPA4C + learned charge head + PME"),
    ("DPA4C-ER-scratch", 43, "scratch", "DeePMD DPA4C + learned charge head + PME"),
]


def load_metrics(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def summarize_record(name, seed, init, architecture, metrics):
    by_q = metrics.get("metrics_by_charge", {})
    frames = sum(int(row.get("test_frames", 0)) for row in by_q.values())
    nforce = sum(int(row.get("test_frames", 0)) for row in by_q.values())
    force_rmse = math.sqrt(
        sum(int(row.get("test_frames", 0)) * float(row["force_component_rmse_eV_A"]) ** 2
            for row in by_q.values()) / nforce
    ) if nforce else None
    energy_rows = [(int(row.get("test_frames", 0)), row.get("offset_corrected_energy_mae_eV"))
                   for row in by_q.values()]
    energy_rows = [(n, float(v)) for n, v in energy_rows if n and v is not None]
    energy_mae = sum(n * v for n, v in energy_rows) / sum(n for n, _ in energy_rows) if energy_rows else None
    selections = list(metrics.get("heldout_minimum_selection", {}).values())
    regrets = [float(row["selected_configuration_regret_eV"]) for row in selections
               if row.get("selected_configuration_regret_eV") is not None]
    charge_maes = [float(row["partial_charge_sum_mae_e"]) for row in by_q.values()
                   if row.get("partial_charge_sum_mae_e") is not None]
    return {
        "model_family": name,
        "seed": seed,
        "initialization": init,
        "architecture": architecture,
        "test_frames": frames,
        "test_sha256": metrics.get("test_sha256", ""),
        "model_sha256": metrics.get("model_sha256", ""),
        "force_component_rmse_eV_A": force_rmse,
        "validation_offset_corrected_energy_mae_eV": energy_mae,
        "mean_heldout_candidate_regret_eV": sum(regrets) / len(regrets) if regrets else None,
        "max_heldout_candidate_regret_eV": max(regrets) if regrets else None,
        "mean_charge_sum_mae_e": sum(charge_maes) / len(charge_maes) if charge_maes else None,
        "result_status": "complete",
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize_seed_groups(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["model_family"]].append(row)
    output = []
    for family, items in sorted(grouped.items()):
        record = {"model_family": family, "seeds": ",".join(str(r["seed"]) for r in items),
                  "n_seeds": len(items)}
        for metric in ("force_component_rmse_eV_A", "validation_offset_corrected_energy_mae_eV",
                       "mean_heldout_candidate_regret_eV", "max_heldout_candidate_regret_eV",
                       "mean_charge_sum_mae_e"):
            values = [float(r[metric]) for r in items if r.get(metric) is not None]
            record[f"{metric}_mean"] = sum(values) / len(values) if values else None
            record[f"{metric}_sd"] = (
                math.sqrt(sum((value - record[f"{metric}_mean"]) ** 2 for value in values) / (len(values) - 1))
                if len(values) > 1 else None
            )
        output.append(record)
    return output


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model_rows = []
    per_charge_rows = []
    missing = []
    planned = list(BASELINES)
    for family, seed, init, architecture in NEW_MODELS:
        model_name = f"{family}-seed{seed}"
        planned.append((family, seed, init, architecture,
                        RESULTS / model_name / "heldout/metrics.json"))
    for family, seed, init, architecture, path in planned:
        report = load_metrics(path)
        if report is None:
            missing.append({"model_family": family, "seed": seed, "metrics_path": str(path)})
            continue
        model_rows.append(summarize_record(family, seed, init, architecture, report))
        for charge, metric in report.get("metrics_by_charge", {}).items():
            per_charge_rows.append({"model_family": family, "seed": seed, "charge": int(charge), **metric})

    tests = {row["test_sha256"] for row in model_rows if row["test_sha256"]}
    summary = {
        "schema": "ERSTREAM_ARCHITECTURE_HELDOUT_METRICS_v1",
        "primary_test_hashes": sorted(tests),
        "all_observed_models_share_primary_test": len(tests) <= 1,
        "observed_checkpoints": len(model_rows),
        "missing_planned_metrics": missing,
        "aggregation": {
            "force_rmse": "square root of test-frame-weighted mean per-charge component RMSE squared",
            "energy_mae": "test-frame-weighted per-charge MAE after offsets fitted on validation only",
            "candidate_regret": "averaged over five charges; held-out single-point frames only",
        },
        "limitations": [
            "test frames are grouped into only two held-out distortion trajectories and are correlated",
            "same-charge, fixed-cell V_Sb1 evaluation does not establish charge-state or defect transfer",
            "the four local zero-shot foundation checkpoints are evaluated on this split; upstream reported points without compatible per-frame forces are not included in this metric table",
            "Born/pair-response accuracy is not scored because no DFPT/Born labels are present",
        ],
    }
    if len(tests) > 1:
        raise ValueError(f"mixed primary held-out test hashes: {sorted(tests)}")
    write_csv(OUT / "HELDOUT_ARCHITECTURE_METRICS.csv", model_rows)
    write_csv(OUT / "HELDOUT_ARCHITECTURE_METRICS_PER_CHARGE.csv", per_charge_rows)
    family_rows = summarize_seed_groups(model_rows)
    write_csv(OUT / "HELDOUT_ARCHITECTURE_FAMILY_SUMMARY.csv", family_rows)
    (OUT / "HELDOUT_ARCHITECTURE_METRICS_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
