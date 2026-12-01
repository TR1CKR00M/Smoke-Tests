#!/usr/bin/env python3
"""Build a QE PBE-D3 cross-code single point from a converged VASP OUTCAR."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ase.io import read


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("outcar", type=Path)
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--pseudo-dir", default="/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/pseudopotentials")
    ap.add_argument("--cutoff-wfc-ry", type=float, default=60.0)
    ap.add_argument("--cutoff-rho-ry", type=float, default=480.0)
    args = ap.parse_args()

    atoms = read(args.outcar, index=-1)
    symbols = set(atoms.get_chemical_symbols())
    if symbols != {"Sb", "Se"} or len(atoms) != 59:
        raise ValueError(f"Expected a 59-atom Sb/Se V_Sb1 cell, got {len(atoms)} atoms, {symbols}")
    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=float)
    if not np.isfinite(energy) or not np.isfinite(forces).all():
        raise ValueError("VASP reference has nonfinite energy or forces")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    poscar = args.output_dir / "q0_reference_geometry.vasp"
    atoms.write(poscar, format="vasp", direct=False, vasp5=True)
    qe_input = args.output_dir / "qe_crosscode_q0.in"
    cell = atoms.cell.array
    lines = [
        "&CONTROL",
        " calculation = 'scf',",
        " restart_mode = 'from_scratch',",
        " prefix = 'vsb1_qe_crosscode_q0',",
        f" pseudo_dir = '{args.pseudo_dir}',",
        " outdir = './qe_tmp',",
        " verbosity = 'high',",
        " tprnfor = .true.,",
        "/",
        "&SYSTEM",
        " ibrav = 0,",
        f" nat = {len(atoms)},",
        " ntyp = 2,",
        f" ecutwfc = {args.cutoff_wfc_ry:.1f},",
        f" ecutrho = {args.cutoff_rho_ry:.1f},",
        " input_dft = 'PBE',",
        " occupations = 'smearing',",
        " smearing = 'gaussian',",
        " degauss = 7.35d-4,",
        " nspin = 2,",
        " tot_magnetization = 1.0,",
        " vdw_corr = 'grimme-d3',",
        " dftd3_version = 3,",
        # VASP IVDW=11 is pairwise D3(zero); keep the three-body term off.
        " dftd3_threebody = .false.,",
        " nosym = .true.,",
        "/",
        "&ELECTRONS",
        " conv_thr = 1.0d-8,",
        " electron_maxstep = 300,",
        " mixing_beta = 0.20,",
        " diagonalization = 'david',",
        "/",
        "ATOMIC_SPECIES",
        "Sb 121.760 Sb.pbe-n-kjpaw_psl.1.0.0.UPF",
        "Se 78.971 Se.pbe-n-kjpaw_psl.1.0.0.UPF",
        "CELL_PARAMETERS angstrom",
    ]
    lines.extend(" ".join(f"{x: .12f}" for x in row) for row in cell)
    lines.append("ATOMIC_POSITIONS angstrom")
    for symbol, position in zip(atoms.get_chemical_symbols(), atoms.positions):
        lines.append(symbol + " " + " ".join(f"{x: .12f}" for x in position))
    lines.extend(("K_POINTS gamma", ""))
    qe_input.write_text("\n".join(lines))

    ref = {
        "source_outcar": str(args.outcar),
        "source_outcar_sha256": sha256(args.outcar),
        "geometry_file": poscar.name,
        "geometry_sha256": sha256(poscar),
        "input_file": qe_input.name,
        "input_sha256": sha256(qe_input),
        "atom_count": len(atoms),
        "cell_angstrom": cell.tolist(),
        "symbols": atoms.get_chemical_symbols(),
        "charge_e": 0,
        "spin_magnetization_e": 1,
        "vasp_reference_energy_eV": energy,
        "vasp_reference_forces_eV_A": forces.tolist(),
        "vasp_reference_max_force_eV_A": float(np.linalg.norm(forces, axis=1).max()),
        "qe_settings": {
            "version": "7.3.1",
            "functional": "PBE",
            "dispersion": "pairwise Grimme D3 zero damping; three-body term off to match VASP IVDW=11",
            "ecutwfc_Ry": args.cutoff_wfc_ry,
            "ecutrho_Ry": args.cutoff_rho_ry,
            "kpoints": "Gamma",
            "spin": "collinear, fixed total magnetization 1 electron",
            "total_charge": "0; neutral periodic cell",
        },
    }
    (args.output_dir / "vasp_reference.json").write_text(json.dumps(ref, indent=2) + "\n")
    print(qe_input)
    print(args.output_dir / "vasp_reference.json")


if __name__ == "__main__":
    main()
