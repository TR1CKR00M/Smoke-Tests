#!/usr/bin/env python3
"""Verify MACE with a graph-level total-charge categorical embedding."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from ase.io import read
from mace.calculators import MACECalculator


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
    atoms = read(args.structure, index=0)
    calc = MACECalculator(
        model_paths=str(args.model), device="cuda", default_dtype="float32"
    )
    rows = []
    for q in (-3, -2, -1, 0, 1):
        current = atoms.copy()
        current.info["charge"] = int(q)
        current.info["total_charge"] = int(q)
        current.calc = calc
        energy = float(current.get_potential_energy())
        forces = np.asarray(current.get_forces(), dtype=float)
        if not np.isfinite(energy) or not np.isfinite(forces).all():
            raise ValueError(f"nonfinite output at total_charge={q}")
        rows.append(
            {
                "total_charge": q,
                "energy_eV": energy,
                "max_force_eV_A": float(np.linalg.norm(forces, axis=1).max()),
            }
        )

    energies = np.asarray([row["energy_eV"] for row in rows])
    result = {
        "model_path": str(args.model),
        "model_sha256": sha256(args.model),
        "input_path": str(args.structure),
        "input_sha256": sha256(args.structure),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "device": "cuda",
        "gpu_name": torch.cuda.get_device_name(0),
        "charge_embedding_key": "total_charge",
        "categorical_offset": 3,
        "finite_energy_force_gate": "PASS",
        "charge_condition_changes_energy": bool(np.ptp(energies) > 1.0e-7),
        "results_by_charge": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
