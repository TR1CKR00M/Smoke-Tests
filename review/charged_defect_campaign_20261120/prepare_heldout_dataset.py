#!/usr/bin/env python3
"""Prepare trajectory-disjoint V_Sb1/PBE training, validation, and test sets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from ase.io import read, write

SPIN_MAP = {-3: 1, -2: 2, -1: 1, 0: 2, 1: 1}
KNOWN_NONCONVERGED = {"pl1/D_-60/OUTCAR_-60"}
MAX_FORCE_NORM_EV_A = 50.0


def parse_charge(dirname: str) -> int | None:
    name = dirname.lower()
    if name == "neu":
        return 0
    match = re.fullmatch(r"mi(\d+)", name)
    if match:
        return -int(match.group(1))
    match = re.fullmatch(r"pl(\d+)", name)
    if match:
        return int(match.group(1))
    return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_root", type=Path, help=".../V_Sb1/DFT_PBE")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--test-trajectories-per-charge", type=int, default=2)
    parser.add_argument("--valid-trajectories-per-charge", type=int, default=2)
    parser.add_argument("--exclude-relative", action="append", default=[])
    args = parser.parse_args()

    raw_root = args.raw_root.resolve()
    out_root = args.output_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    excludes = KNOWN_NONCONVERGED | set(args.exclude_relative)
    trajectories: dict[int, list[dict]] = {}
    audit = {
        "dataset": "Wang et al. Zenodo 22756145 / V_Sb1 PBE+D3",
        "raw_root": str(raw_root),
        "split_seed": args.seed,
        "split_unit": "complete distortion trajectory (one OUTCAR collection)",
        "max_force_norm_ev_angstrom": MAX_FORCE_NORM_EV_A,
        "excluded_nonconverged_relative_paths": sorted(excludes),
        "charge_spin_multiplicity": {str(q): s for q, s in SPIN_MAP.items()},
        "charges": {},
        "frame_counts": {"raw": 0, "kept": 0, "filtered_high_force": 0},
        "read_errors": [],
    }

    for q_dir in sorted(raw_root.iterdir()):
        if not q_dir.is_dir():
            continue
        q = parse_charge(q_dir.name)
        if q is None:
            continue
        per_q = []
        for distortion_dir in sorted(x for x in q_dir.iterdir() if x.is_dir()):
            outcars = sorted(distortion_dir.glob("OUTCAR*"))
            frames = []
            source_records = []
            for outcar in outcars:
                relative_path = outcar.relative_to(raw_root).as_posix()
                if relative_path in excludes:
                    source_records.append({"path": relative_path, "status": "excluded_nonconverged"})
                    continue
                try:
                    parsed = read(str(outcar), index=":")
                    if not isinstance(parsed, list):
                        parsed = [parsed]
                except Exception as exc:
                    audit["read_errors"].append({"path": relative_path, "error": str(exc)})
                    continue
                source_records.append(
                    {"path": relative_path, "sha256": sha256(outcar), "status": "read"}
                )
                for frame_index, atoms in enumerate(parsed):
                    audit["frame_counts"]["raw"] += 1
                    energy = float(atoms.get_potential_energy())
                    forces = np.asarray(atoms.get_forces(), dtype=float)
                    if not np.isfinite(energy) or not np.isfinite(forces).all():
                        raise ValueError(f"Nonfinite DFT label in {relative_path}, frame {frame_index}")
                    fmax = float(np.linalg.norm(forces, axis=1).max())
                    if fmax > MAX_FORCE_NORM_EV_A:
                        audit["frame_counts"]["filtered_high_force"] += 1
                        continue
                    frame = atoms.copy()
                    frame.pbc = True
                    frame.calc = None
                    frame.info = {
                        "REF_energy": energy,
                        "charge": int(q),
                        "total_charge": int(q),
                        "spin": int(SPIN_MAP[q]),
                        "total_spin": int(SPIN_MAP[q]),
                        "external_field": [0.0, 0.0, 0.0],
                        "distortion_label": distortion_dir.name,
                        "trajectory_id": f"q{q:+d}/{distortion_dir.name}",
                        "source_outcar": relative_path,
                        "source_frame_index": frame_index,
                    }
                    frame.arrays["REF_forces"] = forces.copy()
                    frames.append(frame)
                    audit["frame_counts"]["kept"] += 1
            if frames:
                per_q.append(
                    {
                        "charge": q,
                        "distortion": distortion_dir.name,
                        "frames": frames,
                        "source_records": source_records,
                    }
                )
        if per_q:
            trajectories[q] = per_q

    split_frames: dict[str, list] = {"train": [], "valid": [], "test": []}
    split_manifest = {}
    rng = random.Random(args.seed)
    for q, q_traj in sorted(trajectories.items()):
        if len(q_traj) <= args.test_trajectories_per_charge + args.valid_trajectories_per_charge:
            raise ValueError(f"Not enough trajectories for charge {q}: {len(q_traj)}")
        shuffled = list(q_traj)
        rng.shuffle(shuffled)
        n_test = args.test_trajectories_per_charge
        n_valid = args.valid_trajectories_per_charge
        selected = {
            "test": shuffled[:n_test],
            "valid": shuffled[n_test : n_test + n_valid],
            "train": shuffled[n_test + n_valid :],
        }
        split_manifest[str(q)] = {}
        for split, items in selected.items():
            split_manifest[str(q)][split] = []
            for item in items:
                split_frames[split].extend(item["frames"])
                split_manifest[str(q)][split].append(
                    {
                        "distortion": item["distortion"],
                        "frame_count": len(item["frames"]),
                        "source_records": item["source_records"],
                    }
                )

    for split, frames in split_frames.items():
        if not frames:
            raise ValueError(f"Empty split: {split}")
        write(out_root / f"{split}.xyz", frames, format="extxyz")

    audit["trajectory_split"] = split_manifest
    audit["split_frame_counts"] = {key: len(value) for key, value in split_frames.items()}
    audit["split_charge_counts"] = {
        split: dict(Counter(str(frame.info["total_charge"]) for frame in frames))
        for split, frames in split_frames.items()
    }
    audit["output_sha256"] = {
        split: sha256(out_root / f"{split}.xyz") for split in split_frames
    }
    audit["software"] = {"numpy": np.__version__}
    (out_root / "split_manifest.json").write_text(json.dumps(audit, indent=2) + "\n")
    for split in ("train", "valid", "test"):
        print(f"{split}: {len(split_frames[split])} frames -> {out_root / (split + '.xyz')}")
    print("raw/kept/high-force:", audit["frame_counts"])
    print("read errors:", len(audit["read_errors"]))
    print("manifest:", out_root / "split_manifest.json")


if __name__ == "__main__":
    main()
