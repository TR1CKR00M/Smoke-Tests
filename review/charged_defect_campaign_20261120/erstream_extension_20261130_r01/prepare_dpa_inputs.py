#!/usr/bin/env python3
"""Write DPA4C-converter input copies with the total_charge/spin aliases it reads."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from ase.io import read, write
from ase.calculators.singlepoint import SinglePointCalculator


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "source_files": {},
        "prepared_files": {},
        "label_mapping": {
            "energy": "atoms.info['REF_energy'] -> ASE SinglePointCalculator energy -> DeepMD energy.npy",
            "forces": "atoms.arrays['REF_forces'] -> ASE SinglePointCalculator forces -> DeepMD force.npy",
        },
    }
    for split in ("train", "valid", "test"):
        source = args.source_dir / f"{split}.xyz"
        output = args.output_dir / f"{split}_dpa_aliases.xyz"
        frames = read(source, index=":")
        for atoms in frames:
            q = atoms.info.get("total_charge", atoms.info.get("charge"))
            spin = atoms.info.get("total_spin", atoms.info.get("spin"))
            if q is None or spin is None:
                raise ValueError(f"{source} has a frame without total charge or spin")
            atoms.info["charge"] = float(q)
            atoms.info["spin"] = float(spin)
            energy = atoms.info.get("REF_energy")
            forces = atoms.arrays.get("REF_forces")
            if energy is None or forces is None:
                raise ValueError(
                    f"{source} must contain REF_energy in atoms.info and "
                    "REF_forces in atoms.arrays for every frame"
                )
            # DeepMD-LR's pinned converter reads ASE calculator properties,
            # whereas the frozen MACE campaign stores its labels under REF_*.
            # Re-attach those exact values under ASE's standard energy/forces
            # interface so conversion cannot silently emit coordinate-only data.
            atoms.calc = SinglePointCalculator(
                atoms,
                energy=float(energy),
                forces=forces,
            )
        write(output, frames, format="extxyz")
        receipt["source_files"][split] = {"path": str(source), "sha256": sha256(source), "frames": len(frames)}
        receipt["prepared_files"][split] = {"path": str(output), "sha256": sha256(output), "frames": len(frames)}
    (args.output_dir / "input_alias_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
