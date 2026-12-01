#!/usr/bin/env python3
"""Build a SHA256 inventory for the Yile Figure 1 rerun and rendered package."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[3]
MANIFEST = ROOT / "artifact_manifest.json"


def record(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": path.relative_to(WORKSPACE).as_posix(),
        "sha256": digest.hexdigest(),
        "bytes": path.stat().st_size,
    }


def main() -> None:
    files = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path == MANIFEST or "__pycache__" in path.parts:
            continue
        files.append(record(path))

    parent_paths = [
        WORKSPACE / "review/charged_defect_campaign_20261120/YILE_FIG1_FULL_COVERAGE.tsv",
        WORKSPACE / "review/charged_defect_campaign_20261120/YILE_FIG1_COVERAGE_MATRIX.md",
        WORKSPACE / "review/charged_defect_campaign_20261120/figures/figure_manifest.json",
        WORKSPACE / "review/charged_defect_campaign_20261120/build_yile_fig1_complete_matrix.py",
        WORKSPACE / "review/charged_defect_campaign_20261120/plot_yile_fig1_complete_matrix.py",
        *[WORKSPACE / f"review/charged_defect_campaign_20261120/figures/yile_fig1_complete_all_models.{ext}"
          for ext in ("png", "pdf", "svg", "caption.md")],
        *[WORKSPACE / f"review/charged_defect_campaign_20261120/figures/c2_charge_transfer_summary.{ext}"
          for ext in ("png", "pdf", "svg", "caption.md")],
        *sorted((WORKSPACE / "review/charged_defect_campaign_20261120/figures").glob("yile_fig1_coverage.*")),
    ]
    for path in parent_paths:
        if path.is_file():
            files.append(record(path))

    payload = {
        "campaign_id": "yile_fig1_relax_20261125_r01",
        "generated_from": "write_artifact_manifest.py",
        "files": files,
    }
    MANIFEST.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"{MANIFEST}: {len(files)} files")


if __name__ == "__main__":
    main()
