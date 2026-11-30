#!/usr/bin/env python3
"""Create a deterministic compact comparison from C1 metrics JSON files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


FIELDS = (
    "run_id",
    "model_family",
    "training_seed",
    "charge",
    "test_frames",
    "raw_energy_mae_eV",
    "offset_corrected_energy_mae_eV",
    "force_component_rmse_eV_A",
    "within_q_energy_spearman",
    "selected_configuration_regret_eV",
    "test_sha256",
    "model_sha256",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    reports = []
    for path in sorted(args.metrics):
        report = json.loads(path.read_text())
        report["_path"] = path
        reports.append(report)
    if not reports:
        raise SystemExit("No metrics files supplied")

    test_hashes = {item["test_sha256"] for item in reports}
    if len(test_hashes) != 1:
        raise SystemExit(
            "Refusing to compare runs with different test split hashes: "
            + ", ".join(sorted(test_hashes))
        )

    rows = []
    for report in reports:
        model_path = Path(report.get("model_path", ""))
        run_id = model_path.parent.name or report["_path"].parent.name
        family = report.get("model_family", "unknown")
        seed = report.get("training_seed", "")
        for charge, metrics in sorted(
            report["metrics_by_charge"].items(), key=lambda pair: int(pair[0])
        ):
            selection = report["heldout_minimum_selection"][charge]
            rows.append(
                {
                    "run_id": run_id,
                    "model_family": family,
                    "training_seed": seed,
                    "charge": int(charge),
                    "test_frames": metrics["test_frames"],
                    "raw_energy_mae_eV": metrics["raw_energy_mae_eV"],
                    "offset_corrected_energy_mae_eV": metrics[
                        "offset_corrected_energy_mae_eV"
                    ],
                    "force_component_rmse_eV_A": metrics[
                        "force_component_rmse_eV_A"
                    ],
                    "within_q_energy_spearman": metrics[
                        "within_q_energy_spearman"
                    ],
                    "selected_configuration_regret_eV": selection[
                        "selected_configuration_regret_eV"
                    ],
                    "test_sha256": report["test_sha256"],
                    "model_sha256": report["model_sha256"],
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "c1_comparison.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    md_path = args.output_dir / "C1_COMPARISON.md"
    lines = [
        "# C1 held-out comparison",
        "",
        "Generated from the listed per-run `metrics.json` files. All runs use",
        "the same held-out split SHA256: `" + next(iter(test_hashes)) + "`.",
        "This comparison is fixed-cell and single-point; it does not measure",
        "charge-state transfer, relaxed ground-state search, or size transfer.",
        "",
        "| Run | Family | Seed | q | N | Raw E-MAE (eV) | Valid-offset E-MAE (eV) | Force RMSE (eV/Å) | Spearman | Selection regret (eV) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        rho = row["within_q_energy_spearman"]
        rho_str = "NA" if rho is None else f"{rho:.3f}"
        lines.append(
            "| {run_id} | {model_family} | {training_seed} | {charge:+d} | {test_frames} | "
            "{raw_energy_mae_eV:.4f} | {offset_corrected_energy_mae_eV:.4f} | "
            "{force_component_rmse_eV_A:.4f} | {rho} | {selected_configuration_regret_eV:.4f} |".format(
                **row, rho=rho_str
            )
        )
    lines.extend(
        [
            "",
            "The selection regret is computed only among the held-out single-point",
            "frames for that charge state. It is not a relaxed global-minimum score.",
            "No pooled architecture ranking is calculated by this script.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines))
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()
