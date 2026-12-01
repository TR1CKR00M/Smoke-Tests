#!/usr/bin/env python3
"""Summarize numerical availability of pair-response/Born diagnostics."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "results/response_diagnostics"
OUTPUT = ROOT / "tables/ELECTRICAL_RESPONSE_DIAGNOSTICS_SUMMARY.csv"
MODELS = [
    "MACE-ER-T1-scratch-seed42",
    "MACE-ER-T1-scratch-seed43",
    "MACE-ER-T2-scratch-seed42",
    "MACE-ER-T2-scratch-seed43",
    "MACE-ER-OMAT-medium-FT-seed42",
    "MACE-ER-OMAT-medium-FT-seed43",
    "DPA4C-ER-scratch-seed42",
    "DPA4C-ER-scratch-seed43",
]


def finite(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def summarize(model_name: str) -> dict[str, object]:
    path = INPUT / model_name / "born_tensor_diagnostics.json"
    row: dict[str, object] = {
        "model_name": model_name,
        "status": "not_run",
        "model_family": "",
        "model_sha256": "",
        "n_test_frames": 0,
        "n_atoms_min": "",
        "n_atoms_max": "",
        "charges_checked": "",
        "engine": "",
        "response_mode": "",
        "max_charge_sum_abs_error_e": "",
        "max_acoustic_sum_rule_abs_residual_e": "",
        "max_cuda_peak_allocated_MiB": "",
        "max_cuda_peak_reserved_MiB": "",
        "max_first_call_wall_seconds_including_setup": "",
        "interpretation_or_error": "",
        "diagnostic_json": str(path.relative_to(ROOT)) if path.exists() else "",
    }
    if not path.exists():
        return row
    data = json.loads(path.read_text(encoding="utf-8"))
    row["status"] = data.get("status", "unknown")
    row["model_family"] = data.get("model_family", "")
    row["model_sha256"] = data.get("model_sha256", "")
    row["engine"] = data.get("engine", "")
    row["response_mode"] = data.get("response_mode", "")
    rows = data.get("rows") or []
    row["n_test_frames"] = len(rows)
    if rows:
        atoms = [int(v) for r in rows if (v := r.get("n_atoms")) is not None]
        row["n_atoms_min"] = min(atoms) if atoms else ""
        row["n_atoms_max"] = max(atoms) if atoms else ""
        row["charges_checked"] = ",".join(str(r.get("charge")) for r in rows)
        row["engine"] = "; ".join(sorted({str(r.get("engine", "")) for r in rows if r.get("engine")}))
        row["response_mode"] = "; ".join(sorted({str(r.get("response_mode", "")) for r in rows if r.get("response_mode")}))
        metrics = {
            "max_charge_sum_abs_error_e": "charge_sum_abs_error_e",
            "max_acoustic_sum_rule_abs_residual_e": "acoustic_sum_rule_max_abs_residual_e",
            "max_cuda_peak_allocated_MiB": "cuda_peak_allocated_MiB",
            "max_cuda_peak_reserved_MiB": "cuda_peak_reserved_MiB",
            "max_first_call_wall_seconds_including_setup": "first_call_wall_seconds_including_setup",
        }
        for output_key, field in metrics.items():
            values = [finite(r.get(field)) for r in rows]
            finite_values = [v for v in values if v is not None]
            row[output_key] = max(finite_values) if finite_values else ""
    row["interpretation_or_error"] = data.get("interpretation") or data.get("error") or ""
    return row


def main() -> None:
    fields = [
        "model_name", "status", "model_family", "model_sha256", "n_test_frames",
        "n_atoms_min", "n_atoms_max", "charges_checked", "engine", "response_mode",
        "max_charge_sum_abs_error_e", "max_acoustic_sum_rule_abs_residual_e",
        "max_cuda_peak_allocated_MiB", "max_cuda_peak_reserved_MiB",
        "max_first_call_wall_seconds_including_setup", "interpretation_or_error", "diagnostic_json",
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summarize(name) for name in MODELS)
    print(OUTPUT)


if __name__ == "__main__":
    main()
