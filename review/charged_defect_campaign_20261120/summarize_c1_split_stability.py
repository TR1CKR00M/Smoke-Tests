#!/usr/bin/env python3
"""Summarize C1 metrics across independent trajectory splits.

Each --run has the form SPLIT:MODEL:SEED:metrics.json. The script preserves
split-specific results instead of pooling correlated frames across test sets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2 or len(set(x)) == 1 or len(set(y)) == 1:
        return None

    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=values.__getitem__)
        result = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and values[order[j]] == values[order[i]]:
                j += 1
            rank = (i + j - 1) / 2.0 + 1.0
            for k in range(i, j):
                result[order[k]] = rank
            i = j
        return result

    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / (vx * vy) ** 0.5


def parse_run(spec: str) -> tuple[str, str, int, Path]:
    fields = spec.split(":", 3)
    if len(fields) != 4:
        raise argparse.ArgumentTypeError(
            "expected SPLIT:MODEL:SEED:/path/to/metrics.json"
        )
    split, model, seed, path = fields
    return split, model, int(seed), Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, type=parse_run)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    q_rows: list[dict[str, object]] = []
    trajectory_rows: list[dict[str, object]] = []
    split_hashes: dict[str, set[str]] = defaultdict(set)

    for split, model, seed, metrics_path in args.run:
        report = json.loads(metrics_path.read_text())
        predictions_path = metrics_path.with_name("test_predictions.csv")
        if not predictions_path.is_file():
            if metrics_path.name.endswith("_metrics.json"):
                predictions_path = metrics_path.with_name(
                    metrics_path.name.removesuffix("_metrics.json")
                    + "_test_predictions.csv"
                )
        if not predictions_path.is_file():
            raise SystemExit(f"Missing predictions file next to {metrics_path}")
        test_hash = report["test_sha256"]
        split_hashes[split].add(test_hash)

        for charge, metrics in sorted(
            report["metrics_by_charge"].items(), key=lambda item: int(item[0])
        ):
            selection = report["heldout_minimum_selection"][charge]
            q_rows.append(
                {
                    "split": split,
                    "model": model,
                    "seed": seed,
                    "charge": int(charge),
                    "test_frames": metrics["test_frames"],
                    "offset_corrected_energy_mae_eV": metrics[
                        "offset_corrected_energy_mae_eV"
                    ],
                    "force_component_rmse_eV_A": metrics[
                        "force_component_rmse_eV_A"
                    ],
                    "within_q_energy_spearman": metrics[
                        "within_q_energy_spearman"
                    ],
                    "selection_regret_eV": selection[
                        "selected_configuration_regret_eV"
                    ],
                    "test_sha256": test_hash,
                    "metrics_sha256": sha256(metrics_path),
                    "predictions_sha256": sha256(predictions_path),
                }
            )

        groups: dict[tuple[int, str], list[dict[str, str]]] = defaultdict(list)
        with predictions_path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                groups[(int(row["charge"]), row["trajectory_id"])].append(row)
        for (charge, trajectory), rows in sorted(groups.items()):
            ref = [float(row["ref_energy_eV"]) for row in rows]
            pred = [float(row["pred_energy_eV"]) for row in rows]
            ref_best = min(range(len(rows)), key=ref.__getitem__)
            pred_best = min(range(len(rows)), key=pred.__getitem__)
            trajectory_rows.append(
                {
                    "split": split,
                    "model": model,
                    "seed": seed,
                    "charge": charge,
                    "trajectory_id": trajectory,
                    "frames": len(rows),
                    "within_trajectory_energy_spearman": spearman(ref, pred),
                    "selection_regret_eV": ref[pred_best] - ref[ref_best],
                    "dft_min_frame": rows[ref_best]["source_frame_index"],
                    "model_min_frame": rows[pred_best]["source_frame_index"],
                    "test_sha256": test_hash,
                }
            )

    bad = {split: hashes for split, hashes in split_hashes.items() if len(hashes) != 1}
    if bad:
        raise SystemExit(f"Runs labelled as one split use different test hashes: {bad}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    q_fields = list(q_rows[0])
    trajectory_fields = list(trajectory_rows[0])
    q_path = args.output_dir / "c1_split_metrics.csv"
    trajectory_path = args.output_dir / "c1_trajectory_audit.csv"
    for path, rows, fields in (
        (q_path, q_rows, q_fields),
        (trajectory_path, trajectory_rows, trajectory_fields),
    ):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    lines = [
        "# C1 independent trajectory-split audit",
        "",
        "Results remain separated by test split; frame metrics are not pooled.",
        "This is fixed-cell, single-point evidence and does not test charge-state,",
        "defect-type, or size transfer. Each charge has two held-out trajectories",
        "per split, so per-trajectory outcomes are more informative than frame count.",
        "",
        "## Per-charge held-out metrics",
        "",
        "| Split | Model | Seed | q | N frames | Offset E-MAE (eV) | Force RMSE (eV/Å) | Spearman | Regret (eV) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in q_rows:
        rho = row["within_q_energy_spearman"]
        lines.append(
            f"| {row['split']} | {row['model']} | {row['seed']} | {row['charge']:+d} | "
            f"{row['test_frames']} | {row['offset_corrected_energy_mae_eV']:.4f} | "
            f"{row['force_component_rmse_eV_A']:.4f} | "
            f"{'NA' if rho is None else f'{rho:.3f}'} | {row['selection_regret_eV']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Per-trajectory ranking and selection",
            "",
            "| Split | Model | Seed | q | Trajectory | Frames | Spearman | Regret (eV) |",
            "|---|---|---:|---:|---|---:|---:|---:|",
        ]
    )
    for row in trajectory_rows:
        rho = row["within_trajectory_energy_spearman"]
        lines.append(
            f"| {row['split']} | {row['model']} | {row['seed']} | {row['charge']:+d} | "
            f"{row['trajectory_id']} | {row['frames']} | "
            f"{'NA' if rho is None else f'{rho:.3f}'} | {row['selection_regret_eV']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Per-trajectory regret is the DFT energy gap between the model-selected",
            "and DFT-selected frame within that held-out trajectory. It is not a",
            "relaxed minimum. See the adjacent CSVs for input hashes and frame IDs.",
            "",
        ]
    )
    report_path = args.output_dir / "C1_INDEPENDENT_SPLIT_AUDIT.md"
    report_path.write_text("\n".join(lines))
    print(report_path)
    print(q_path)
    print(trajectory_path)


if __name__ == "__main__":
    main()
