#!/usr/bin/env python3
"""Add new MACE-ER and DPA4C-ER relaxations to the versioned Figure 1 matrix."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
BASE = CAMPAIGN / "yile_fig1_relax_20261125_r01/tables/YILE_FIG1_COMPLETE_POINT_MATRIX.csv"
RESULTS = HERE / "results"
TABLES = HERE / "tables"
OUT_APPEND = TABLES / "ERSTREAM_EXTENSION_POINT_MATRIX.csv"
OUT_COMPLETE = TABLES / "YILE_FIG1_ER_COMPLETE_POINT_MATRIX.csv"
OUT_COVERAGE = TABLES / "YILE_FIG1_ER_COMPLETE_POINT_COVERAGE.tsv"
OUT_SUMMARY = TABLES / "YILE_FIG1_ER_MATRIX_SUMMARY.json"

CHARGES = (-3, -2, -1, 0, 1)
Q_LABEL = {-3: "mi3", -2: "mi2", -1: "mi1", 0: "neu", 1: "pl1"}
DISTORTIONS = [f"D_{d}" for d in range(-60, 61, 10)]

MODELS = [
    ("MACE-ER-T1-scratch-seed42", "MACE-ER-T1-scratch", 42, "mace-er"),
    ("MACE-ER-T1-scratch-seed43", "MACE-ER-T1-scratch", 43, "mace-er"),
    ("MACE-ER-T2-scratch-seed42", "MACE-ER-T2-scratch", 42, "mace-er"),
    ("MACE-ER-T2-scratch-seed43", "MACE-ER-T2-scratch", 43, "mace-er"),
    ("MACE-ER-OMAT-medium-FT-seed42", "MACE-ER-OMAT-medium-FT", 42, "mace-er"),
    ("MACE-ER-OMAT-medium-FT-seed43", "MACE-ER-OMAT-medium-FT", 43, "mace-er"),
    ("DPA4C-ER-scratch-seed42", "DPA4C-ER-scratch", 42, "dpa4c-er"),
    ("DPA4C-ER-scratch-seed43", "DPA4C-ER-scratch", 43, "dpa4c-er"),
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def finite(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def truth(value: object) -> bool | None:
    if value is None or str(value) == "":
        return None
    if str(value).lower() in {"true", "1", "yes"}:
        return True
    if str(value).lower() in {"false", "0", "no"}:
        return False
    return None


def model_sha(model_name: str) -> str:
    path = RESULTS / model_name / "model.sha256"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").split()[0]


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    base_rows = read_csv(BASE)
    fields = list(base_rows[0])
    dft = {}
    for row in base_rows:
        if row["source"] != "Rockfish rerun" or row["model_name"] == "DFT Reference":
            continue
        key = (int(row["charge"]), row["distortion_label"])
        dft.setdefault(key, row)

    appended: list[dict[str, object]] = []
    expected_per_model = {}
    for model_name, family, seed, model_type in MODELS:
        source_file = RESULTS / model_name / "processed/relax_per_structure.csv"
        result_rows = read_csv(source_file) if source_file.exists() else []
        by_key = {
            (int(row["charge"]), row["distortion"]): row
            for row in result_rows
        }
        expected_keys = [
            (q, label)
            for q in CHARGES
            for label in (DISTORTIONS + (["Unperturbed", "Rattled"] if q == -3 else []))
        ]
        expected_per_model[model_name] = len(expected_keys)
        qmins: dict[int, float] = {}
        for q in CHARGES:
            values = [
                finite(by_key.get((q, label), {}).get("mlip_energy_eV"))
                for label in (DISTORTIONS + (["Unperturbed", "Rattled"] if q == -3 else []))
                if truth(by_key.get((q, label), {}).get("bfgs_converged"))
            ]
            values = [value for value in values if value is not None]
            if values:
                qmins[q] = min(values)

        sha = model_sha(model_name)
        overlap = (
            "Primary C1 train/validation; 55/65 common Figure-1 grid starts overlap; "
            "9 common-grid starts are in primary test; q=-3 extra starts separately recorded"
        )
        for q, label in expected_keys:
            ref = dft.get((q, label))
            if ref is None:
                raise ValueError(f"No frozen DFT reference row for q={q}, {label}")
            result = by_key.get((q, label))
            converged = truth(result.get("bfgs_converged")) if result else None
            energy = finite(result.get("mlip_energy_eV")) if result else None
            relative = (
                energy - qmins[q]
                if energy is not None and converged and q in qmins
                else None
            )
            dft_converged = truth(ref.get("dft_reference_converged"))
            same_rmsd = finite(result.get("rmsd_all_A")) if result else None
            global_rmsd = finite(result.get("rmsd_to_global_dft_ground_state_A")) if result else None
            global_success = truth(result.get("global_ground_state_rmsd_success_le_0p1_A")) if result else None
            distortion_number = finite(ref.get("distortion_percent"))
            start_kind = "bond_distortion" if label.startswith("D_") else label.lower()
            row: dict[str, object] = {
                "record_id": f"rockfish::{model_name}::q{q:+d}::{label}",
                "source": "Rockfish rerun",
                "source_commit": "erstream_extension_20261130_r01",
                "model_name": model_name,
                "model_family": family,
                "model_type": model_type,
                "pbc_handling": "periodic",
                "seed": str(seed),
                "evaluation_scope": "primary C1 split; complete 67-start Figure 1 relaxation roster",
                "training_overlap": overlap,
                "model_sha256": sha,
                "charge": q,
                "charge_label": Q_LABEL[q],
                "distortion_label": label,
                "distortion_percent": distortion_number,
                "start_kind": start_kind,
                "profile_plot_include": label.startswith("D_") or (q == -3 and label == "Unperturbed"),
                "model_energy_eV": energy,
                "model_relative_energy_eV": relative,
                "dft_energy_eV": finite(ref.get("dft_energy_eV")),
                "dft_relative_energy_eV": finite(ref.get("dft_relative_energy_eV")),
                "dft_reference_converged": dft_converged,
                "relaxation_attempted": result is not None,
                "relaxation_converged": converged,
                "relaxation_steps": int(result["bfgs_steps"]) if result and result.get("bfgs_steps") else None,
                "rmsd_to_global_dft_ground_state_A": global_rmsd,
                "global_ground_state_rmsd_success_le_0p1_A": global_success,
                "rmsd_to_same_distortion_dft_A": same_rmsd,
                "same_distortion_rmsd_valid": bool(converged and dft_converged) if result else None,
                "output_state": (
                    "missing_output" if result is None else
                    "model_failure" if not converged else
                    "relaxed"
                ),
                "error": result.get("error", "") if result else "no relaxation output row",
            }
            appended.append(row)

    keys = [r["record_id"] for r in base_rows] + [r["record_id"] for r in appended]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate point identifiers in base + ER extension matrix")
    with OUT_APPEND.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(appended)
    complete = base_rows + appended
    with OUT_COMPLETE.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(complete)

    status_counts = Counter(r["output_state"] for r in appended)
    coverage_fields = [
        "record_id", "source", "model_name", "model_family", "charge", "distortion_label",
        "distortion_percent", "start_kind", "point_record_present", "profile_energy_available",
        "relaxation_attempted", "relaxation_converged", "dft_reference_converged",
        "global_ground_state_rmsd_available", "same_distortion_rmsd_valid", "status",
    ]
    with OUT_COVERAGE.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=coverage_fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in appended:
            writer.writerow({
                "record_id": row["record_id"], "source": row["source"], "model_name": row["model_name"],
                "model_family": row["model_family"], "charge": row["charge"],
                "distortion_label": row["distortion_label"], "distortion_percent": row["distortion_percent"],
                "start_kind": row["start_kind"], "point_record_present": True,
                "profile_energy_available": row["model_relative_energy_eV"] is not None,
                "relaxation_attempted": row["relaxation_attempted"],
                "relaxation_converged": row["relaxation_converged"],
                "dft_reference_converged": row["dft_reference_converged"],
                "global_ground_state_rmsd_available": row["rmsd_to_global_dft_ground_state_A"] is not None,
                "same_distortion_rmsd_valid": row["same_distortion_rmsd_valid"], "status": row["output_state"],
            })

    summary = {
        "schema": "YILE_FIG1_ER_COMPLETE_POINT_MATRIX_v1",
        "base_rows_preserved": len(base_rows),
        "er_extension_rows": len(appended),
        "combined_rows": len(complete),
        "expected_rows_by_new_model": expected_per_model,
        "actual_rows_by_new_model": dict(Counter(r["model_name"] for r in appended)),
        "status_counts_for_new_models": dict(status_counts),
        "new_relaxation_converged": sum(truth(r["relaxation_converged"]) is True for r in appended),
        "new_relaxation_attempted": sum(truth(r["relaxation_attempted"]) is True for r in appended),
        "new_profile_energies_available": sum(r["model_relative_energy_eV"] is not None for r in appended),
        "figure_start_roster": "13 distortions per q plus q=-3 Unperturbed and Rattled; Rattled is not plotted on the distortion axis",
        "files": {"extension": OUT_APPEND.name, "combined": OUT_COMPLETE.name, "coverage": OUT_COVERAGE.name},
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
