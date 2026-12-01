#!/usr/bin/env python3
"""Evaluate a trained charge-aware model on the frozen C1 split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from ase.io import read

Q_VALUES = (-3, -2, -1, 0, 1)
SPIN_MULTIPLICITY = {-3: 1, -2: 2, -1: 1, 0: 2, 1: 1}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2.0 + 1.0
        i = j
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--valid", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--model-family", choices=("mace", "polar", "mace_er"), default="mace_er")
    ap.add_argument("--training-seed", type=int, default=42)
    ap.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    ap.add_argument("--head", default=None)
    args = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("C1 evaluation requires an allocated CUDA GPU")
    if args.model_family == "polar":
        from mace.calculators import mace_polar

        calculator = mace_polar(
            model=str(args.model),
            device="cuda",
            default_dtype="float32",
            pbc_handling="pbc",
        )
    elif args.model_family == "mace_er":
        from mace_er.ase import LongRangeCalculator

        calculator = LongRangeCalculator(
            model_paths=str(args.model),
            device="cuda",
            default_dtype=args.dtype,
            pbc_handling="pbc",
        )
    else:
        from mace.calculators import MACECalculator

        calculator = MACECalculator(
            model_paths=str(args.model), device="cuda", default_dtype="float32", head=args.head
        )

    def predict(xyz: Path) -> list[dict]:
        frames = read(xyz, index=":")
        records = []
        for index, atoms in enumerate(frames):
            q = int(atoms.info["total_charge"])
            if q not in Q_VALUES:
                raise ValueError(f"Unexpected charge {q} in {xyz} frame {index}")
            if args.model_family == "polar":
                atoms.info.update(
                    charge=q,
                    spin=SPIN_MULTIPLICITY[q],
                    total_spin=SPIN_MULTIPLICITY[q],
                    external_field=[0.0, 0.0, 0.0],
                )
            elif args.model_family == "mace_er":
                atoms.info.update(total_charge=q, charge=q)
            # ASE does not compare atoms.info when deciding whether a cached
            # calculator result is reusable. Reset so charge changes always
            # trigger a fresh long-range solve even for identical coordinates.
            calculator.reset()
            atoms.calc = calculator
            ep = float(atoms.get_potential_energy())
            fp = np.asarray(atoms.get_forces(), dtype=float)
            charge_sum = None
            if args.model_family in ("polar", "mace_er"):
                polar_charges = calculator.results.get("charges")
                if polar_charges is None:
                    raise ValueError(f"PolarMACE did not return atom charges for {xyz} frame {index}")
                charge_sum = float(np.asarray(polar_charges, dtype=float).sum())
            er = float(atoms.info["REF_energy"])
            fr = np.asarray(atoms.arrays["REF_forces"], dtype=float)
            if not np.isfinite(ep) or not np.isfinite(fp).all():
                raise ValueError(f"Nonfinite prediction for {xyz} frame {index}")
            records.append(
                {
                    "index": index,
                    "charge": q,
                    "trajectory_id": str(atoms.info.get("trajectory_id", "")),
                    "distortion_label": str(atoms.info.get("distortion_label", "")),
                    "source_outcar": str(atoms.info.get("source_outcar", "")),
                    "source_frame_index": int(atoms.info.get("source_frame_index", -1)),
                    "ref_energy_eV": er,
                    "pred_energy_eV": ep,
                    "energy_error_eV": ep - er,
                    "predicted_partial_charge_sum_e": charge_sum,
                    "ref_forces": fr,
                    "pred_forces": fp,
                }
            )
        return records

    valid = predict(args.valid)
    test = predict(args.test)
    offsets = {
        q: float(np.mean([r["energy_error_eV"] for r in valid if r["charge"] == q]))
        for q in Q_VALUES
    }

    by_q: dict[int, list[dict]] = defaultdict(list)
    for record in test:
        by_q[record["charge"]].append(record)
    metrics = {}
    selection = {}
    for q in Q_VALUES:
        rows = by_q[q]
        eerr = np.asarray([r["energy_error_eV"] for r in rows])
        ferr = np.concatenate(
            [(r["pred_forces"] - r["ref_forces"]).reshape(-1) for r in rows]
        )
        force_vector_norm = np.concatenate(
            [np.linalg.norm(r["pred_forces"] - r["ref_forces"], axis=1) for r in rows]
        )
        metrics[str(q)] = {
            "test_frames": len(rows),
            "raw_energy_mae_eV": float(np.mean(np.abs(eerr))),
            "raw_energy_rmse_eV": float(np.sqrt(np.mean(eerr**2))),
            "valid_offset_eV_removed": offsets[q],
            "offset_corrected_energy_mae_eV": float(np.mean(np.abs(eerr - offsets[q]))),
            "offset_corrected_energy_rmse_eV": float(np.sqrt(np.mean((eerr - offsets[q])**2))),
            "within_q_energy_spearman": spearman(
                np.asarray([r["ref_energy_eV"] for r in rows]),
                np.asarray([r["pred_energy_eV"] for r in rows]),
            ),
            "force_component_rmse_eV_A": float(np.sqrt(np.mean(ferr**2))),
            "force_component_mae_eV_A": float(np.mean(np.abs(ferr))),
            "force_atom_vector_error_mae_eV_A": float(np.mean(force_vector_norm)),
        }
        if args.model_family in ("polar", "mace_er"):
            charge_errors = np.asarray(
                [r["predicted_partial_charge_sum_e"] - q for r in rows], dtype=float
            )
            metrics[str(q)]["partial_charge_sum_mae_e"] = float(
                np.mean(np.abs(charge_errors))
            )
            metrics[str(q)]["partial_charge_sum_max_abs_error_e"] = float(
                np.max(np.abs(charge_errors))
            )
        best_dft = min(rows, key=lambda r: r["ref_energy_eV"])
        best_model = min(rows, key=lambda r: r["pred_energy_eV"])
        regret = best_model["ref_energy_eV"] - best_dft["ref_energy_eV"]
        selection[str(q)] = {
            "test_candidate_frames": len(rows),
            "dft_selected_candidate": best_dft["source_outcar"],
            "dft_selected_source_frame_index": best_dft["source_frame_index"],
            "dft_selected_trajectory_id": best_dft["trajectory_id"],
            "dft_selected_distortion_label": best_dft["distortion_label"],
            "dft_selected_ref_energy_eV": best_dft["ref_energy_eV"],
            "model_selected_candidate": best_model["source_outcar"],
            "model_selected_source_frame_index": best_model["source_frame_index"],
            "model_selected_trajectory_id": best_model["trajectory_id"],
            "model_selected_distortion_label": best_model["distortion_label"],
            "model_selected_pred_energy_eV": best_model["pred_energy_eV"],
            "selected_configuration_regret_eV": float(regret),
            "within_20meV_of_dft_minimum": bool(regret <= 0.020),
            "metric_scope": "lowest-energy selection among held-out single-point frames; not a relaxed ground-state search",
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "test_predictions.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=(
                "index",
                "charge",
                "trajectory_id",
                "distortion_label",
                "source_outcar",
                "source_frame_index",
                "ref_energy_eV",
                "pred_energy_eV",
                "energy_error_eV",
                "validation_offset_eV",
                "offset_corrected_energy_error_eV",
                "force_component_rmse_eV_A",
                "predicted_partial_charge_sum_e",
                "partial_charge_sum_error_e",
            ),
        )
        writer.writeheader()
        for r in test:
            force_rmse = float(
                np.sqrt(np.mean((r["pred_forces"] - r["ref_forces"]) ** 2))
            )
            writer.writerow(
                {
                    k: r[k]
                    for k in (
                        "index",
                        "charge",
                        "trajectory_id",
                        "distortion_label",
                        "source_outcar",
                        "source_frame_index",
                        "ref_energy_eV",
                        "pred_energy_eV",
                        "energy_error_eV",
                    )
                }
                | {
                    "validation_offset_eV": offsets[r["charge"]],
                    "offset_corrected_energy_error_eV": r["energy_error_eV"] - offsets[r["charge"]],
                    "force_component_rmse_eV_A": force_rmse,
                    "predicted_partial_charge_sum_e": r["predicted_partial_charge_sum_e"],
                    "partial_charge_sum_error_e": (
                        ""
                        if r["predicted_partial_charge_sum_e"] is None
                        else r["predicted_partial_charge_sum_e"] - r["charge"]
                    ),
                }
            )

    report = {
        "model_path": str(args.model),
        "model_sha256": sha256(args.model),
        "model_family": args.model_family,
        "training_seed": args.training_seed,
        "valid_path": str(args.valid),
        "valid_sha256": sha256(args.valid),
        "test_path": str(args.test),
        "test_sha256": sha256(args.test),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "inference_dtype": args.dtype,
        "gpu": torch.cuda.get_device_name(0),
        "energy_offset_calibration": "one mean residual per charge, fitted only on validation split",
        "metrics_by_charge": metrics,
        "heldout_minimum_selection": selection,
        "limitations": [
            "held-out split excludes complete distortion trajectories but all configurations are from one fixed 59-atom V_Sb1 cell",
            "energies are PBE+D3 and charge-conditioned; cross-charge formation energies require chemical-potential and finite-size conventions",
            "minimum-selection score is only among existing held-out single-point frames, not independent relaxed minima",
            "the MACE-ER model is conditioned on total charge but not on the campaign's total-spin/multiplicity label",
        ],
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.output_dir / "metrics.json")


if __name__ == "__main__":
    main()
