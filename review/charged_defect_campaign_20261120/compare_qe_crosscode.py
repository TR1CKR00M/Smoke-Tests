#!/usr/bin/env python3
"""Compare QE cross-code forces to the exact VASP reference geometry/labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ase.io import read


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("reference_json", type=Path)
    ap.add_argument("qe_output", type=Path)
    ap.add_argument("report", type=Path)
    args = ap.parse_args()
    ref = json.loads(args.reference_json.read_text())
    vasp_f = np.asarray(ref["vasp_reference_forces_eV_A"], dtype=float)
    qe_atoms = read(args.qe_output, index=-1, format="espresso-out")
    qe_f = np.asarray(qe_atoms.get_forces(), dtype=float)
    if qe_f.shape != vasp_f.shape:
        raise ValueError(f"Force shape mismatch: QE {qe_f.shape}, VASP {vasp_f.shape}")
    diff = qe_f - vasp_f
    vasp_e = float(ref["vasp_reference_energy_eV"])
    qe_e = float(qe_atoms.get_potential_energy())
    report = {
        "vasp_reference": ref["source_outcar"],
        "qe_output": str(args.qe_output),
        "atom_count": len(qe_atoms),
        "q_e": 0,
        "vasp_energy_eV": vasp_e,
        "qe_energy_eV": qe_e,
        "raw_cross_code_energy_difference_eV": qe_e - vasp_e,
        "warning": "Raw VASP/QE absolute total energies are not directly comparable because the PAW datasets and energy references differ.",
        "force_component_rmse_eV_A": float(np.sqrt(np.mean(diff**2))),
        "force_component_mae_eV_A": float(np.mean(np.abs(diff))),
        "per_atom_force_vector_error_mean_eV_A": float(np.mean(np.linalg.norm(diff, axis=1))),
        "vasp_force_component_rmse_eV_A_from_zero": float(np.sqrt(np.mean(vasp_f**2))),
        "qe_force_component_rmse_eV_A_from_zero": float(np.sqrt(np.mean(qe_f**2))),
        "assessment": "single-point cross-code pilot only; not an accepted DFT reference or a VASP-label replacement",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
