#!/usr/bin/env python3
"""Run one held geometry at several Q values and inspect LES latent charges."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from ase.io import read
from mace import data
from mace.data import KeySpecification
from mace.tools import torch_geometric, torch_tools, utils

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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("This audit requires an allocated CUDA GPU")
    torch_tools.set_default_dtype("float32")
    model = torch.load(args.model, map_location=device)
    model = model.to(device)
    model.eval()

    template = read(args.structure, index=0)
    if not np.isfinite(template.positions).all():
        raise ValueError("input coordinates are nonfinite")
    z_table = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])
    keyspec = KeySpecification(
        info_keys={
            "total_charge": "total_charge",
            "total_spin": "total_spin",
            "external_field": "external_field",
        }
    )

    rows = []
    for q in (-3, -2, -1, 0, 1):
        current = template.copy()
        current.info["total_charge"] = int(q)
        current.info["total_spin"] = int(SPIN_MULTIPLICITY[q])
        current.info["external_field"] = [0.0, 0.0, 0.0]
        config = data.config_from_atoms(
            current, key_specification=keyspec, head_name="Default"
        )
        graph = data.AtomicData.from_config(
            config,
            z_table=z_table,
            cutoff=float(model.r_max),
            heads=model.heads,
        )
        batch = torch_geometric.Batch.from_data_list([graph]).to(device)
        output = model(batch.to_dict(), compute_stress=False)

        energy = float(output["energy"].detach().reshape(-1)[0].cpu())
        forces = output["forces"].detach().cpu().numpy()
        latent = output.get("latent_charges")
        if latent is None:
            raise ValueError("MACELES did not expose latent_charges in model output")
        latent_array = latent.detach().cpu().numpy().reshape(-1)
        if not np.isfinite(energy) or not np.isfinite(forces).all():
            raise ValueError(f"nonfinite energy or forces at total_charge={q}")
        if not np.isfinite(latent_array).all():
            raise ValueError(f"nonfinite latent charges at total_charge={q}")

        rows.append(
            {
                "total_charge": q,
                "spin_multiplicity": SPIN_MULTIPLICITY[q],
                "energy_eV": energy,
                "max_force_eV_A": float(np.linalg.norm(forces, axis=1).max()),
                "latent_charge_sum_e": float(latent_array.sum()),
                "latent_charge_sum_error_e": float(latent_array.sum() - q),
                "latent_charge_count": int(latent_array.size),
                "latent_charge_min_e": float(latent_array.min()),
                "latent_charge_max_e": float(latent_array.max()),
            }
        )

    result = {
        "model_path": str(args.model),
        "model_sha256": sha256(args.model),
        "input_path": str(args.structure),
        "input_sha256": sha256(args.structure),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0),
        "finite_energy_force_charge_gate": "PASS",
        "charge_embedding_key": "total_charge",
        "categorical_offset": 3,
        "latent_charge_sum_is_constrained": False,
        "latent_charge_sum_audit": "MEASURED_NOT_CONSTRAINED",
        "results_by_charge": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
