#!/usr/bin/env python3
"""Evaluate released MACE-POLAR-1-M on one Sb2Se3 cell at five charge states."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from ase.io import read
from mace.calculators import mace_polar

SPIN_MULTIPLICITY = {-3: 1, -2: 2, -1: 1, 0: 2, 1: 1}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("This audit requires an allocated CUDA GPU")
    calc = mace_polar(
        model=str(args.model),
        device="cuda",
        default_dtype="float32",
        pbc_handling="pbc",
    )
    frames = read(args.structure, index=":")
    structures_by_charge = {int(atoms.info["total_charge"]): atoms for atoms in frames}
    if set(structures_by_charge) != {-3, -2, -1, 0, 1}:
        raise ValueError("input must contain one frame for every benchmark charge")
    if any(not np.isfinite(atoms.positions).all() for atoms in frames):
        raise ValueError("input coordinates are nonfinite")

    rows = []
    for q in (-3, -2, -1, 0, 1):
        atoms = structures_by_charge[q].copy()
        atoms.info["charge"] = int(q)
        atoms.info["total_charge"] = int(q)
        atoms.info["spin"] = int(SPIN_MULTIPLICITY[q])
        atoms.info["total_spin"] = int(SPIN_MULTIPLICITY[q])
        atoms.info["external_field"] = [0.0, 0.0, 0.0]
        atoms.calc = calc
        energy = float(atoms.get_potential_energy())
        forces = np.asarray(atoms.get_forces(), dtype=float)
        reference_energy = float(atoms.info["REF_energy"])
        reference_forces = np.asarray(atoms.arrays["REF_forces"], dtype=float)
        if not np.isfinite(energy) or not np.isfinite(forces).all():
            raise ValueError(f"nonfinite energy or force at total_charge={q}")
        if not np.isfinite(reference_energy) or not np.isfinite(reference_forces).all():
            raise ValueError(f"nonfinite reference at total_charge={q}")
        row = {
            "total_charge": q,
            "spin_multiplicity": SPIN_MULTIPLICITY[q],
            "energy_eV": energy,
            "reference_energy_eV": reference_energy,
            "energy_error_eV": energy - reference_energy,
            "max_force_eV_A": float(np.linalg.norm(forces, axis=1).max()),
            "reference_max_force_eV_A": float(
                np.linalg.norm(reference_forces, axis=1).max()
            ),
            "force_rmse_eV_A": float(
                np.sqrt(np.mean((forces - reference_forces) ** 2))
            ),
            "calc_result_keys": sorted(calc.results),
        }
        for key in ("charges", "density_coefficients", "spin_charge_density"):
            value = calc.results.get(key)
            if value is not None:
                array = np.asarray(value, dtype=float)
                if not np.isfinite(array).all():
                    raise ValueError(f"nonfinite {key} at total_charge={q}")
                row[f"{key}_shape"] = list(array.shape)
                row[f"{key}_min"] = float(array.min())
                row[f"{key}_max"] = float(array.max())
                if key == "charges":
                    row["partial_charge_sum_e"] = float(array.sum())
        rows.append(row)

    result = {
        "model_path": str(args.model),
        "model_sha256": sha256(args.model),
        "model_release": "mace_polar_1 / MACE-POLAR-1-M",
        "input_path": str(args.structure),
        "input_sha256": sha256(args.structure),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "device": "cuda",
        "gpu_name": torch.cuda.get_device_name(0),
        "pbc_handling": "pbc",
        "finite_energy_force_gate": "PASS",
        "interpretation": "five validation-frame interface smoke only; raw cross-functional energies are not comparable",
        "results_by_charge": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
