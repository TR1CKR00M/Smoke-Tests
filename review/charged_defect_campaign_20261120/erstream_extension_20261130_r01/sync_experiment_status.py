#!/usr/bin/env python3
"""Synchronize the arm tracker from copied per-model result artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATUS = ROOT / "experiment_status.tsv"
RESULTS = ROOT / "results"
NEW_FAMILIES = {
    "MACE-ER-T1-scratch",
    "MACE-ER-T2-scratch",
    "MACE-ER-OMAT-medium-FT",
    "DPA4C-ER-scratch",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    with STATUS.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
        fields = list(rows[0])

    for row in rows:
        family = row["model_family"]
        if family not in NEW_FAMILIES:
            continue
        model_name = f"{family}-seed{row['seed']}"
        model_dir = RESULTS / model_name
        metrics_path = model_dir / "heldout/metrics.json"
        relax_path = model_dir / "processed/relax_per_structure.csv"

        if metrics_path.is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            row["status"] = "heldout_evaluated"
            row["test_sha256"] = metrics.get("test_sha256", row["test_sha256"])
            row["checkpoint_sha256"] = metrics.get("model_sha256", row["checkpoint_sha256"])
            row["metrics_sha256"] = sha256(metrics_path)

        if relax_path.is_file():
            with relax_path.open(newline="", encoding="utf-8") as stream:
                relax_rows = list(csv.DictReader(stream))
            converged = [r for r in relax_rows if str(r.get("bfgs_converged", "")).lower() == "true"]
            row["relax_rows"] = str(len(relax_rows))
            row["converged_rows"] = str(len(converged))
            failed = [r for r in relax_rows if str(r.get("bfgs_converged", "")).lower() != "true"]
            reasons = sorted({
                (
                    f"q={r.get('charge')} {r.get('distortion')}: {r.get('error')}"
                    if r.get("error") else
                    f"q={r.get('charge')} {r.get('distortion')} did not converge "
                    f"within {r.get('bfgs_steps', 'unknown')} BFGS steps "
                    f"(MLIP energy={r.get('mlip_energy_eV', 'unknown')} eV)"
                )
                for r in failed
            })
            row["failure_reason"] = "; ".join(reasons)
            if metrics_path.is_file():
                row["status"] = "heldout_evaluated_relaxed"

    with STATUS.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"synchronized {len(rows)} model/seed rows into {STATUS.name}")


if __name__ == "__main__":
    main()
