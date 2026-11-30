#!/usr/bin/env python3
"""Screening anisotropic Makov–Payne image terms for an orthogonal cell.

This is a decision-gate calculation, not a replacement for a full
Kumagai–Oba correction from relaxed defect and bulk reference calculations.
It evaluates the Ewald self-potential of a point charge plus uniform
background after the standard dielectric-coordinate transformation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import math
from pathlib import Path

E2_EV_ANGSTROM = 14.3996454784255

# Published Sb2Se3 tensors. 2022 values: HSE06 electronic + optB86b-vdW
# ionic contribution; 2025 PE values are a second-method sensitivity check.
TENSORS = {
    "Wang2022_static": (85.64, 128.18, 15.00),
    "Wang2022_electronic": (15.11, 14.92, 10.53),
    "Andriyevsky2025_PE_static": (12.98, 82.10, 99.10),
}


def poscar_lengths(path: Path) -> tuple[float, float, float]:
    lines = path.read_text().splitlines()
    scale = float(lines[1].split()[0])
    if scale <= 0:
        raise ValueError("This screen expects a positive POSCAR scale factor")
    vectors = [[float(v) * scale for v in lines[i].split()[:3]] for i in (2, 3, 4)]
    lengths = tuple(math.sqrt(sum(x * x for x in row)) for row in vectors)
    # The transformation below assumes the cell axes are orthogonal.
    for i, j in ((0, 1), (0, 2), (1, 2)):
        dot = sum(vectors[i][k] * vectors[j][k] for k in range(3))
        if abs(dot) > 1e-8 * lengths[i] * lengths[j]:
            raise ValueError("This screen currently supports orthogonal cells only")
    return lengths


def ewald_self_potential(lengths: tuple[float, float, float], nmax: int) -> float:
    """Periodic unit-charge potential at the origin, in inverse Angstrom."""
    volume = math.prod(lengths)
    eta = math.sqrt(math.pi) / volume ** (1.0 / 3.0)
    real = 0.0
    reciprocal = 0.0
    integer_vectors = itertools.product(range(-nmax, nmax + 1), repeat=3)
    for n in integer_vectors:
        if n == (0, 0, 0):
            continue
        radius = math.sqrt(sum((n[i] * lengths[i]) ** 2 for i in range(3)))
        real += math.erfc(eta * radius) / radius
    integer_vectors = itertools.product(range(-nmax, nmax + 1), repeat=3)
    for n in integer_vectors:
        if n == (0, 0, 0):
            continue
        g2 = sum((2.0 * math.pi * n[i] / lengths[i]) ** 2 for i in range(3))
        reciprocal += math.exp(-g2 / (4.0 * eta * eta)) / g2
    reciprocal *= 4.0 * math.pi / volume
    return (
        real
        + reciprocal
        - 2.0 * eta / math.sqrt(math.pi)
        - math.pi / (volume * eta * eta)
    )


def correction_per_q2(cell: tuple[float, float, float], eps: tuple[float, float, float], nmax: int) -> float:
    """Positive correction magnitude, eV per q^2, for one axis assignment."""
    transformed = tuple(cell[i] / math.sqrt(eps[i]) for i in range(3))
    v_transformed = ewald_self_potential(transformed, nmax)
    v_physical = v_transformed / math.sqrt(math.prod(eps))
    return -0.5 * E2_EV_ANGSTROM * v_physical


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("poscar", type=Path)
    parser.add_argument("--nmax", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cell = poscar_lengths(args.poscar)
    sha = hashlib.sha256(args.poscar.read_bytes()).hexdigest()
    rows = []
    for name, eps in TENSORS.items():
        assignments = [
            correction_per_q2(cell, tuple(p), args.nmax)
            for p in itertools.permutations(eps)
        ]
        low, high = min(assignments), max(assignments)
        for q in (0, -1, -2, -3):
            for linear_scale in (1, 2, 4):
                # The leading image term scales as 1/L for a uniformly scaled cell.
                lo = low * q * q / linear_scale
                hi = high * q * q / linear_scale
                rows.append(
                    {
                        "structure": str(args.poscar),
                        "structure_sha256": sha,
                        "cell_lengths_angstrom": ";".join(f"{x:.6f}" for x in cell),
                        "dielectric_source": name,
                        "epsilon_diagonal": ";".join(f"{x:.4f}" for x in eps),
                        "axis_assignment": "all_6_permutations_min_max",
                        "charge_e": q,
                        "linear_cell_scale": linear_scale,
                        "ewald_cutoff_nmax": args.nmax,
                        "correction_min_eV": f"{lo:.8f}",
                        "correction_max_eV": f"{hi:.8f}",
                        "delta_to_2x_min_eV": f"{(lo - lo / 2.0):.8f}",
                        "delta_to_2x_max_eV": f"{(hi - hi / 2.0):.8f}",
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"cell lengths (A): {cell}")
    print(f"POSCAR SHA256: {sha}")
    for name, eps in TENSORS.items():
        vals = [correction_per_q2(cell, tuple(p), args.nmax) for p in itertools.permutations(eps)]
        print(
            f"{name}: epsilon={eps}; per-q^2={min(vals):.6f}..{max(vals):.6f} eV; "
            f"q=-1={min(vals)*1000:.1f}..{max(vals)*1000:.1f} meV; "
            f"q=-2={min(vals)*4000:.1f}..{max(vals)*4000:.1f} meV; "
            f"q=-3={min(vals)*9000:.1f}..{max(vals)*9000:.1f} meV"
        )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
