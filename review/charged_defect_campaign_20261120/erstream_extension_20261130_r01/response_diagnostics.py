#!/usr/bin/env python3
"""Record Born-tensor availability and internal consistency for C1 models.

This is an output-path diagnostic, not comparison to DFPT: the C1 dataset has
no Born or dielectric-response labels. MACE-ER uses the official nvalchemi
engine's recompute mode; DPA4C-ER uses the pinned deepmd-lr nvalchemi engine.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from ase.io import read

SPIN_MULTIPLICITY = {-3: 1, -2: 2, -1: 1, 0: 2, 1: 1}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-family", choices=("mace_er", "dpa4c_er"), required=True)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Born-tensor diagnostics require an allocated CUDA GPU")
    frames = read(args.test, index=":")
    first_by_charge = {}
    for index, atoms in enumerate(frames):
        charge = int(atoms.info["total_charge"])
        first_by_charge.setdefault(charge, (index, atoms))
    if set(first_by_charge) != set(SPIN_MULTIPLICITY):
        raise ValueError(f"expected all five C1 charge states, found {sorted(first_by_charge)}")

    if args.model_family == "mace_er":
        from mace_er.nvalchemi import Thermo, build_evaluator

        runtime = "mace_er.nvalchemi; response_mode=recompute"
        loaded_model = str(args.model)
        model_load_seconds = None
    else:
        from deepmd_lr.nvalchemi import Thermo, build_evaluator
        from deepmd_lr.ase import load_model as load_dpa_model

        runtime = "deepmd_lr.nvalchemi; compute_born=True"
        model_load_start = time.perf_counter()
        loaded_model = load_dpa_model(str(args.model), device="cuda")
        model_load_seconds = time.perf_counter() - model_load_start

    arrays = {}
    rows = []
    for charge in sorted(first_by_charge):
        frame_index, atoms0 = first_by_charge[charge]
        atoms = atoms0.copy()
        atoms.info.update(total_charge=charge, charge=charge,
                          total_spin=SPIN_MULTIPLICITY[charge],
                          spin=SPIN_MULTIPLICITY[charge])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        if args.model_family == "mace_er":
            try:
                evaluator = build_evaluator(
                    str(args.model), atoms, devices=["cuda:0"], device="cuda",
                    default_dtype=args.dtype, total_charge=charge, compute_born=True,
                    response_mode="recompute",
                )
            except ValueError as exc:
                message = str(exc)
                if "Born charges" not in message or "receptive field" not in message:
                    raise
                args.output_dir.mkdir(parents=True, exist_ok=True)
                report = {
                    "schema": "ERSTREAM_BORN_OUTPUT_DIAGNOSTICS_v1",
                    "status": "unsupported_by_engine_for_model_receptive_field",
                    "model_name": args.model_name,
                    "model_family": args.model_family,
                    "model_path": str(args.model),
                    "model_sha256": sha256(args.model),
                    "test_path": str(args.test),
                    "test_sha256": sha256(args.test),
                    "unsupported_charge_checked": charge,
                    "engine": runtime,
                    "error": message,
                    "interpretation": (
                        "Born response was refused by the pinned engine because this model's "
                        "charge head is not one-hop local. This is an engine/model-architecture "
                        "support limit, not evidence about the physical accuracy of its response."
                    ),
                }
                output = args.output_dir / "born_tensor_diagnostics.json"
                output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                print(output)
                return
        else:
            evaluator = build_evaluator(
                loaded_model, atoms, devices=["cuda:0"], compute_born=True,
                charge_spin=(charge, SPIN_MULTIPLICITY[charge]),
            )
        thermo = Thermo.from_atoms(evaluator, atoms)
        energy = float(thermo.evaluate())
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak_allocated_mib = torch.cuda.max_memory_allocated() / (1024**2)
        peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024**2)
        results = evaluator.results
        if "born_charge" not in results:
            raise KeyError(f"engine did not return born_charge; returned {sorted(results)}")
        born = as_numpy(results["born_charge"])
        if born.ndim == 4 and born.shape[0] == 1:
            born = born[0]
        if born.shape != (len(atoms), 3, 3):
            raise ValueError(f"unexpected Born tensor shape {born.shape} for {len(atoms)} atoms")
        finite = bool(np.isfinite(born).all() and np.isfinite(energy))
        if not finite:
            raise ValueError(f"nonfinite response output for q={charge}")

        predicted_charges = results.get("charges", results.get("charge"))
        charge_sum_error = None
        if predicted_charges is not None:
            predicted_charges = as_numpy(predicted_charges).reshape(-1)
            if predicted_charges.size == len(atoms):
                charge_sum_error = float(abs(predicted_charges.sum() - charge))
        sum_tensor = born.sum(axis=0)
        asr = float(np.max(np.abs(sum_tensor - charge * np.eye(3))))
        key = f"{args.model_name}__q{charge:+d}"
        arrays[key] = born
        rows.append({
            "model_name": args.model_name,
            "model_family": args.model_family,
            "model_sha256": sha256(args.model),
            "charge": charge,
            "test_frame_index": frame_index,
            "test_frame_id": str(atoms.info.get("trajectory_id", "")),
            "n_atoms": len(atoms),
            "engine": runtime,
            "response_mode": "recompute" if args.model_family == "mace_er" else "native partitioned backward",
            "eps_inf": 1.0,
            "finite": finite,
            "charge_sum_abs_error_e": charge_sum_error,
            "acoustic_sum_rule_max_abs_residual_e": asr,
            "mean_abs_born_component_e": float(np.mean(np.abs(born))),
            "max_abs_born_component_e": float(np.max(np.abs(born))),
            "energy_eV_diagnostic_only": energy,
            "first_call_wall_seconds_including_setup": elapsed,
            "checkpoint_load_included_in_wall_seconds": args.model_family == "mace_er",
            "preloaded_model_load_wall_seconds": model_load_seconds,
            "cuda_peak_allocated_MiB": peak_allocated_mib,
            "cuda_peak_reserved_MiB": peak_reserved_mib,
            "bec_array_key": key,
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "born_tensor_diagnostics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.output_dir / "born_tensors.npz", **arrays)
    report = {
        "schema": "ERSTREAM_BORN_OUTPUT_DIAGNOSTICS_v1",
        "status": "computed",
        "model_name": args.model_name,
        "model_family": args.model_family,
        "model_path": str(args.model),
        "model_sha256": sha256(args.model),
        "test_path": str(args.test),
        "test_sha256": sha256(args.test),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "rows": rows,
        "interpretation": "Numerical output and sum-rule diagnostic only. The dataset has no DFPT/Born tensors or epsilon_inf reference; neither finite values nor the acoustic sum rule establish physical response accuracy.",
    }
    (args.output_dir / "born_tensor_diagnostics.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(args.output_dir / "born_tensor_diagnostics.json")


if __name__ == "__main__":
    main()
