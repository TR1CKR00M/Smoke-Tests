#!/usr/bin/env python3
"""Join the upstream Yile Figure 1 points with the complete Rockfish rerun."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAMPAIGN = ROOT / "yile_fig1_relax_20261125_r01"
TABLES = CAMPAIGN / "tables"
SOURCE = CAMPAIGN / "reference_inputs/yile_grid_study_all_distortions.csv"
POINTS = TABLES / "YILE_FIG1_RELAXATION_POINT_MATRIX.csv"
GS = TABLES / "YILE_FIG1_GROUND_STATE_RMSD.csv"
OUT = TABLES / "YILE_FIG1_COMPLETE_POINT_MATRIX.csv"
COVERAGE = TABLES / "YILE_FIG1_COMPLETE_POINT_COVERAGE.tsv"
SUMMARY = TABLES / "YILE_FIG1_COMPLETE_MATRIX_SUMMARY.json"

FIELDS = [
    "record_id", "source", "source_commit", "model_name", "model_family", "model_type",
    "pbc_handling", "seed", "evaluation_scope", "training_overlap", "model_sha256",
    "charge", "charge_label", "distortion_label", "distortion_percent", "start_kind",
    "profile_plot_include", "model_energy_eV", "model_relative_energy_eV",
    "dft_energy_eV", "dft_relative_energy_eV", "dft_reference_converged",
    "relaxation_attempted", "relaxation_converged", "relaxation_steps",
    "rmsd_to_global_dft_ground_state_A", "global_ground_state_rmsd_success_le_0p1_A",
    "rmsd_to_same_distortion_dft_A", "same_distortion_rmsd_valid",
    "output_state", "error",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t" if path.suffix == ".tsv" else ","))


def truth(value: str | None) -> bool | None:
    if value is None or value == "":
        return None
    if value.lower() in {"true", "1", "yes"}:
        return True
    if value.lower() in {"false", "0", "no"}:
        return False
    return None


def start_kind(label: str) -> str:
    if label.startswith("Bond_Distortion_") or label.startswith("D_"):
        return "bond_distortion"
    if label.lower() == "unperturbed":
        return "unperturbed"
    if label.lower() == "rattled":
        return "rattled"
    return "other"


def as_float(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def main() -> None:
    source_rows = read_csv(SOURCE)
    point_rows = read_csv(POINTS)
    gs_rows = read_csv(GS)
    if len(source_rows) != 469 or len(point_rows) != 871:
        raise ValueError(f"input row count changed: upstream={len(source_rows)}, Rockfish={len(point_rows)}")
    gs_map = {(r["model_name"], int(r["charge"]), r["distortion"]): r for r in gs_rows}

    source_models = sorted({r["model_name"] for r in source_rows})
    source_labels = [f"Bond_Distortion_{x:.1f}%" for x in range(-60, 61, 10)]
    expected_source = {
        (model, q, label)
        for model in source_models for q in (-3, -2, -1, 0, 1)
        for label in (source_labels + (["Unperturbed", "Rattled"] if q == -3 else []))
    }
    alias_to_charge = {"mi3": -3, "mi2": -2, "mi1": -1, "neu": 0, "pl1": 1}
    rockfish_labels = [f"D_{x}" for x in range(-60, 61, 10)]
    roster_rows = read_csv(CAMPAIGN / "model_matrix.tsv")
    expected_rockfish = set()
    for model in roster_rows:
        for alias in model["charges"].split(","):
            q = alias_to_charge[alias]
            labels = rockfish_labels + (["Unperturbed", "Rattled"] if q == -3 else [])
            expected_rockfish.update((model["model_name"], q, label) for label in labels)
    actual_source = {(r["model_name"], int(r["charge"]), r["distortion_label"]) for r in source_rows}
    actual_rockfish = {(r["model_name"], int(r["charge"]), r["distortion"]) for r in point_rows}
    missing_source, extra_source = expected_source - actual_source, actual_source - expected_source
    missing_rockfish, extra_rockfish = expected_rockfish - actual_rockfish, actual_rockfish - expected_rockfish
    if missing_source or extra_source or missing_rockfish or extra_rockfish:
        raise ValueError(
            f"frozen Figure 1 roster mismatch: source missing/extra={len(missing_source)}/{len(extra_source)}; "
            f"Rockfish missing/extra={len(missing_rockfish)}/{len(extra_rockfish)}"
        )

    rows: list[dict] = []
    for r in source_rows:
        label = r["distortion_label"]
        kind = start_kind(label)
        model = r["model_name"]
        rows.append({
            "record_id": f"yile::{model}::q{int(r['charge']):+d}::{label}",
            "source": "Yile reported Figure 1 data",
            "source_commit": "fe3ca5115e28c34ae2a380be7f7830547bf6adb9",
            "model_name": model,
            "model_family": model.removesuffix(" (Local)"),
            "model_type": r["model_type"],
            "pbc_handling": r["pbc_handling"],
            "seed": "reported result; seed metadata not present in source CSV",
            "evaluation_scope": "published Figure 1 result",
            "training_overlap": "not specified in source CSV",
            "model_sha256": "",
            "charge": int(r["charge"]),
            "charge_label": { -3:"mi3", -2:"mi2", -1:"mi1", 0:"neu", 1:"pl1" }[int(r["charge"])],
            "distortion_label": label,
            "distortion_percent": as_float(r["distortion_percent"]),
            "start_kind": kind,
            "profile_plot_include": kind == "bond_distortion" or (int(r["charge"]) == -3 and kind == "unperturbed"),
            "model_energy_eV": as_float(r["energy_eV"]),
            "model_relative_energy_eV": as_float(r["rel_energy_eV"]),
            "dft_energy_eV": None,
            "dft_relative_energy_eV": None,
            "dft_reference_converged": None,
            "relaxation_attempted": r["model_type"] != "dft",
            "relaxation_converged": None,
            "relaxation_steps": None,
            "rmsd_to_global_dft_ground_state_A": as_float(r["rmsd_to_dft_gs_A"]),
            "global_ground_state_rmsd_success_le_0p1_A": truth(r["within_threshold"]),
            "rmsd_to_same_distortion_dft_A": None,
            "same_distortion_rmsd_valid": None,
            "output_state": "reported_upstream",
            "error": "",
        })

    for r in point_rows:
        charge = int(r["charge"])
        label = r["distortion"]
        model = r["model_name"]
        gs = gs_map.get((model, charge, label), {})
        kind = start_kind(label)
        rows.append({
            "record_id": f"rockfish::{model}::q{charge:+d}::{label}",
            "source": "Rockfish rerun",
            "source_commit": "yile_fig1_relax_20261125_r01",
            "model_name": model,
            "model_family": r["method_family"],
            "model_type": r["kind"],
            "pbc_handling": "periodic",
            "seed": r["seed"] or "unseeded checkpoint",
            "evaluation_scope": r["scope"],
            "training_overlap": r["training_overlap"],
            "model_sha256": r["model_sha256"],
            "charge": charge,
            "charge_label": r["charge_label"],
            "distortion_label": label,
            "distortion_percent": as_float(r["distortion_percent"]),
            "start_kind": kind,
            "profile_plot_include": kind == "bond_distortion" or (charge == -3 and kind == "unperturbed"),
            "model_energy_eV": as_float(r["mlip_energy_eV"]),
            "model_relative_energy_eV": as_float(r["mlip_relative_energy_eV"]),
            "dft_energy_eV": as_float(r["dft_energy_eV"]),
            "dft_relative_energy_eV": as_float(r["dft_relative_energy_eV"]),
            "dft_reference_converged": truth(r["dft_converged"]),
            "relaxation_attempted": True,
            "relaxation_converged": truth(r["bfgs_converged"]),
            "relaxation_steps": int(r["bfgs_steps"]) if r["bfgs_steps"] else None,
            "rmsd_to_global_dft_ground_state_A": as_float(gs.get("rmsd_to_dft_ground_state_A")),
            "global_ground_state_rmsd_success_le_0p1_A": truth(gs.get("rmsd_success_le_0p1_A")),
            "rmsd_to_same_distortion_dft_A": as_float(r["rmsd_all_A"]),
            "same_distortion_rmsd_valid": truth(r["paired_rmsd_valid"]),
            "output_state": r["output_state"],
            "error": r["error"],
        })

    keys = [(r["source"], r["model_name"], r["charge"], r["distortion_label"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise AssertionError("duplicate source × model × charge × distortion record")
    rows.sort(key=lambda r: (r["source"], r["model_name"], r["charge"], r["distortion_percent"] or 9999, r["distortion_label"]))

    with OUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    cov_fields = ["record_id", "source", "model_name", "model_family", "charge", "distortion_label",
                  "distortion_percent", "start_kind", "point_record_present", "profile_energy_available",
                  "relaxation_attempted", "relaxation_converged", "dft_reference_converged",
                  "global_ground_state_rmsd_available", "same_distortion_rmsd_valid", "status"]
    with COVERAGE.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=cov_fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for r in rows:
            has_energy = r["model_relative_energy_eV"] is not None
            if r["source"] == "Yile reported Figure 1 data":
                status = "reported_source_point"
            elif r["relaxation_converged"]:
                status = "relaxation_converged" if has_energy else "converged_no_finite_profile_energy"
            elif r["relaxation_attempted"]:
                status = "attempted_relaxation_not_converged" if has_energy else "attempted_relaxation_not_converged_no_profile_energy"
            elif not has_energy:
                status = "attempted_no_finite_profile_energy"
            else:
                status = "relaxation_converged"
            writer.writerow({
                "record_id": r["record_id"], "source": r["source"], "model_name": r["model_name"],
                "model_family": r["model_family"], "charge": r["charge"],
                "distortion_label": r["distortion_label"], "distortion_percent": r["distortion_percent"],
                "start_kind": r["start_kind"], "point_record_present": True,
                "profile_energy_available": has_energy, "relaxation_attempted": r["relaxation_attempted"],
                "relaxation_converged": r["relaxation_converged"],
                "dft_reference_converged": r["dft_reference_converged"],
                "global_ground_state_rmsd_available": r["rmsd_to_global_dft_ground_state_A"] is not None,
                "same_distortion_rmsd_valid": r["same_distortion_rmsd_valid"], "status": status,
            })

    status_counts = Counter()
    for r in rows:
        if r["source"] == "Yile reported Figure 1 data":
            status_counts["reported_source_point"] += 1
        elif r["relaxation_converged"]:
            status_counts["relaxation_converged" if r["model_relative_energy_eV"] is not None else "converged_no_finite_profile_energy"] += 1
        else:
            status_counts["attempted_relaxation_not_converged" if r["model_relative_energy_eV"] is not None else "attempted_relaxation_not_converged_no_profile_energy"] += 1
    model_counts = Counter((r["source"], r["model_name"]) for r in rows)
    summary = {
        "schema": "YILE_FIG1_COMPLETE_POINT_MATRIX_v1",
        "upstream_yile_commit": "fe3ca5115e28c34ae2a380be7f7830547bf6adb9",
        "upstream_rows": len(source_rows),
        "rockfish_rows": len(point_rows),
        "total_rows": len(rows),
        "unique_source_model_charge_distortion_keys": len(set(keys)),
        "unique_model_source_pairs": len(model_counts),
        "upstream_expected_point_cells": len(expected_source),
        "upstream_missing_extra_point_cells": [len(missing_source), len(extra_source)],
        "rockfish_frozen_roster_models": len(roster_rows),
        "rockfish_expected_point_cells": len(expected_rockfish),
        "rockfish_missing_extra_point_cells": [len(missing_rockfish), len(extra_rockfish)],
        "source_rows_by_status": dict(status_counts),
        "expected_records_from_frozen_rosters": len(source_rows) + len(point_rows),
        "missing_records_from_frozen_rosters": len(missing_source) + len(missing_rockfish),
        "note": "Every upstream and Rockfish attempted point is retained. Failed relaxations remain explicit rows; Rattled is retained in tables but not plotted against the bond-distortion axis.",
        "files": {"point_matrix": OUT.name, "coverage_matrix": COVERAGE.name},
    }
    SUMMARY.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
