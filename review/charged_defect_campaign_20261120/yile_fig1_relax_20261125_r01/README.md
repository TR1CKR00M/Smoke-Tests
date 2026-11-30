# Yile Figure 1 relaxation comparison — 2026-11-25 run

## Status

The full Rockfish matrix has finished and the first publication-style figure package is rendered. It evaluates 29 model/checkpoint entries over their declared charge scope: 871 model × charge × starting-structure rows. This is the 65-point common distortion grid plus the q=−3 `Unperturbed` and `Rattled` starts. The four startup failures caused by a blank-seed TSV parsing bug were preserved in the logs and rerun successfully in a repair array.

Of 871 relaxation attempts, 809 converged within the fixed 200-step ASE BFGS budget; 62 did not. All four q=+1 continuous-Q LOCO checkpoints (two MACE-Q and two MACELES-Q seeds) failed to converge on all 13 starts. Ten additional isolated starts failed across Polar and categorical-Q checkpoints. They remain failures in the point matrix. The q=+1, D_-60 DFT reference is unconverged and excluded from paired same-distortion RMSD; the 803 valid pairs are counted explicitly in the table.

## What this compares

- The original Yile data are stored locally from the public repository at commit `fe3ca5115e28c34ae2a380be7f7830547bf6adb9`. Its two CSVs contain 469 profile rows (7 series × 67 starts) and ground-state summaries for all six original MLIP lines. In the source plot, q=−3 `Unperturbed` is included at x=0 alongside the explicit 0% point; `Rattled` is excluded from the distortion axis. The CSV inputs, Rockfish DFT structure/output hash manifest, and SHA256 package inventory are under `reference_inputs/` and `artifact_manifest.json`.
- Current Rockfish results add MACE-MH-1, MACE-MPA-0-Medium, MACE-OMAT-0-Medium, MACE-POLAR-1-M zero-shot, one local C1 Polar fine-tune, C1 categorical MACE-Q/MACELES-Q, and two-seed C2 continuous-Q LOCO MACE-Q/MACELES-Q models.
- The original Yile Polar FT, FT Stage2, and pbc checkpoint weights were not available for a fresh Rockfish rerun. Their published CSV results are retained as separate `Yile` source rows in panel a. The local C1 Polar checkpoint is not a substitute for those original weights; C1 Q models also overlap training/validation labels. C2 LOCO models hold out the evaluated charge, but this 13/15-start sweep extends beyond the four-path frozen C2 test subset.
- Spin multiplicity follows the campaign convention q→(1,2,1,2,1) for q=(−3,−2,−1,0,+1); it was not reconstructed from each DFT OUTCAR.
- MACE-POLAR's absolute energy reference differs from the VASP PBE pseudopotential energy zero. The plotted values are normalized within each model and composition; no absolute cross-model total-energy comparison is made. The released checkpoint's atomic reference energies are recorded in the [official model config](https://github.com/ACEsuit/mace-foundations/blob/main/mace_polar_1/config-mace-polar-1.yaml).

## Main files

- `tables/YILE_FIG1_RELAXATION_POINT_MATRIX.csv`: all 871 model/start rows, convergence, paired DFT mask, energy, and per-distortion RMSD.
- `tables/YILE_FIG1_RELAXATION_PROFILE_MATRIX.csv`: family × charge × distortion means, seed SD, and paired-RMSD coverage.
- `tables/YILE_FIG1_GROUND_STATE_RMSD.csv`: per-start RMSD to each charge's global PBE+D3 ground-state geometry, used for Figure 1 marker semantics.
- `tables/YILE_FIG1_GROUND_STATE_SUMMARY.csv`: predicted global minima, ground-state hits, and RMSD by model and charge.
- `tables/YILE_FIG1_RERUN_AGREEMENT.csv`: common-grid profile and ground-state agreement against the previous Yile results for MH-1, MPA-0, and OMAT-0.
- `tables/YILE_FIG1_COMPLETE_POINT_MATRIX.csv`: merged point-level matrix containing every Yile source point and every Rockfish attempt (1,340 rows, no missing frozen-roster records).
- `tables/YILE_FIG1_COMPLETE_POINT_COVERAGE.tsv` and `tables/YILE_FIG1_COMPLETE_MATRIX_SUMMARY.json`: point-level source/attempt/convergence coverage with failed relaxations preserved.
- `tables/YILE_FIG1_RELAXATION_COVERAGE.tsv`: model × charge relaxation coverage; `tables/collection_status.json` records collection counts.
- `figures/yile_fig1a_ground_state_rmsd.{png,pdf,svg}`: Yile source ground-state RMSDs beside current Rockfish results.
- `figures/yile_fig1_published_profiles.{png,pdf,svg}`: source-faithful re-render of Yile's original six-model profile curves from its published CSV.
- `figures/yile_fig1_full_baseline_profiles.{png,pdf,svg}`: five-charge profile panels b–f for the available baseline/Polar checkpoints.
- `figures/yile_fig1_mace_les_charge_profiles.{png,pdf,svg}`: five-charge MACE-Q/MACELES-Q categorical and continuous-Q comparison.
- `figures/yile_fig1_rmsd_success_matrix.{png,pdf,svg}`: same-distortion paired relaxation RMSD success fraction, separate from global-ground-state RMSD.
- `../figures/yile_fig1_complete_all_models.{png,pdf,svg}`: unified 3 × 5 all-charge profile atlas generated from the merged matrix; each row separates Yile source models, current foundation/POLAR, and current MACE/MACELES.

Captions sit beside each figure. `artifact_manifest.json` records input/model/script/output hashes, including local raw-geometry hashes. Compact processed tables, Slurm logs, and the preflight receipt are committed; raw `.extxyz` geometries and model/checkpoint binaries remain in the local/Rockfish archives at `/scratch16/pclancy3/ycao73/charged_defect_lr_20261120_r01/runs/yile_fig1_relax_20261125_r01` and are omitted from Git.

## Reproduction commands

From the workspace root:

```bash
python review/charged_defect_campaign_20261120/yile_fig1_relax_20261125_r01/collect_results.py
python review/charged_defect_campaign_20261120/yile_fig1_relax_20261125_r01/compare_yile_rerun.py
PYTHONPATH=/Users/alina/Documents/Codex/plot_library_recovered/src /Users/alina/Documents/Codex/plot_library/.venv/bin/python review/charged_defect_campaign_20261120/yile_fig1_relax_20261125_r01/plot_results.py
PYTHONPATH=/Users/alina/Documents/Codex/plot_library_recovered/src /Users/alina/Documents/Codex/plot_library/.venv/bin/python review/charged_defect_campaign_20261120/yile_fig1_relax_20261125_r01/plot_yile_reference.py
python review/charged_defect_campaign_20261120/build_yile_coverage_matrix.py
```

The MACE-MH-1 current rerun matches the previous common-grid relative profiles to 3.0 meV mean absolute error across charges; MPA-0 to 12.7 meV; OMAT-0 to 4.0 meV. Ground-state labels can differ for near-degenerate minima even where the relative profile RMSDs are small, so use the charge-resolved agreement table instead of claiming exact ground-state identity for every baseline.
