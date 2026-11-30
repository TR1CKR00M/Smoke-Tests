# C1 fixed-cell held-out results (seed 42)

Updated 2026-11-21. This is a preliminary one-seed result for the fixed-cell
59-atom V_Sb1 PBE+D3 benchmark. It is a trajectory-disjoint held-out test:
523 test frames, with all five charge states represented. Energy offsets are
fitted separately per charge using validation frames only.

## Per-charge energy and force metrics

| Model | q | N | Raw E-MAE (eV) | Valid-offset E-MAE (eV) | Force RMSE (eV/Å) | Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|
| MACE-Q | -3 | 79 | 0.2434 | 0.3308 | 0.0299 | 0.999 |
| MACE-Q | -2 | 117 | 0.4033 | 0.0903 | 0.0207 | 0.963 |
| MACE-Q | -1 | 86 | 0.0919 | 0.1192 | 0.0273 | 0.999 |
| MACE-Q | 0 | 127 | 0.5951 | 0.4617 | 0.0800 | -0.112 |
| MACE-Q | 1 | 114 | 2.4168 | 1.1261 | 0.1242 | -0.057 |
| MACELES-Q | -3 | 79 | 0.1978 | 0.6273 | 0.0279 | 0.996 |
| MACELES-Q | -2 | 117 | 0.3407 | 0.0768 | 0.0198 | 0.994 |
| MACELES-Q | -1 | 86 | 0.2080 | 0.0900 | 0.0245 | 0.998 |
| MACELES-Q | 0 | 127 | 0.9788 | 0.5164 | 0.0814 | -0.123 |
| MACELES-Q | 1 | 114 | 1.6861 | 1.1511 | 0.1221 | -0.137 |

## Held-out candidate selection

| Model | q | DFT minimum (OUTCAR; source frame) | Model-selected (OUTCAR; source frame) | Regret (eV) | Within 20 meV? |
|---|---:|---|---|---:|:---:|
| MACE-Q | -3 | `mi3/Unperturbed/OUTCAR_Un (frame 25)` | `mi3/Unperturbed/OUTCAR_Un (frame 25)` | 0.0000 | yes |
| MACE-Q | -2 | `mi2/D_-40/OUTCAR_-40 (frame 67)` | `mi2/D_-40/OUTCAR_-40 (frame 52)` | 0.0037 | yes |
| MACE-Q | -1 | `mi1/D_20/OUTCAR_20 (frame 42)` | `mi1/D_20/OUTCAR_20 (frame 42)` | 0.0000 | yes |
| MACE-Q | 0 | `neu/D_-40/OUTCAR_-40 (frame 84)` | `neu/D_50/OUTCAR_50 (frame 41)` | 0.2515 | no |
| MACE-Q | 1 | `pl1/D_-20/OUTCAR_-20 (frame 60)` | `pl1/D_-20/OUTCAR_-20 (frame 18)` | 0.5884 | no |
| MACELES-Q | -3 | `mi3/Unperturbed/OUTCAR_Un (frame 25)` | `mi3/Unperturbed/OUTCAR_Un (frame 25)` | 0.0000 | yes |
| MACELES-Q | -2 | `mi2/D_-40/OUTCAR_-40 (frame 67)` | `mi2/D_-40/OUTCAR_-40 (frame 59)` | 0.0017 | yes |
| MACELES-Q | -1 | `mi1/D_20/OUTCAR_20 (frame 42)` | `mi1/D_20/OUTCAR_20 (frame 42)` | 0.0000 | yes |
| MACELES-Q | 0 | `neu/D_-40/OUTCAR_-40 (frame 84)` | `neu/D_50/OUTCAR_50 (frame 41)` | 0.2515 | no |
| MACELES-Q | 1 | `pl1/D_-20/OUTCAR_-20 (frame 60)` | `pl1/D_-20/OUTCAR_-20 (frame 20)` | 0.5120 | no |

## Interpretation

- Both models rank the held-out q=−3, −2, and −1 distortions well (Spearman
  ρ ≥ 0.963) and select a test-frame minimum within 3.7 meV of the DFT
  minimum. This only means selection among the already computed single-point
  test frames; it is not a relaxed-ground-state search.
- Both models fail on q=0 and +1: the energy-ranking correlations are negative
  and the selected-frame regret is 0.2515 eV at q=0 and 0.512–0.588 eV at
  q=+1. Their force-component RMSE also rises to about 0.08 eV/Å (q=0) and
  0.12 eV/Å (q=+1), versus about 0.02–0.03 eV/Å for q=−3…−1.
- There is no uniform MACE-Q vs MACELES-Q winner across charge states.
  MACELES-Q has lower raw energy MAE at q=−2 and +1; after validation-offset
  correction it is slightly better at q=−2 and slightly worse at q=+1. At
  q=−1, MACE-Q has lower raw MAE but MACELES-Q has lower offset-corrected MAE.
  Both share the q=0/+1 ranking failure. The q=−3 offset-corrected MAE is much
  worse than raw MAE for MACELES-Q, showing that one validation bias correction
  does not transfer uniformly to this test subset.
- These are single-seed metrics. The fixed-cell split tests unseen distortion
  trajectories with every charge state represented in training; it is not
  charge-state transfer, defect transfer, or supercell-size transfer.
- The direct charge-energy-readout ablation has completed on the same seed42
  split. It changes raw energy offsets but does not repair the q=0/+1 ranking
  failures; see the [ablation report](../c1_readout_seed42/READOUT_ABLATION.md)
  and [four-model comparison](../c1_combined/C1_COMPARISON.md). Polar held-out
  evaluation and seed43 evaluation are still pending, so no overall model
  ranking is justified.

## Provenance and limits

- Source data: Wang, Mosquera-Lois & Walsh V_Sb1 59-atom trajectories; train /
  validation / test = 2,261 / 685 / 523 frames; whole trajectories are kept
  within a single split. Per-charge test counts for q=(−3, −2, −1, 0, +1) are
  (79, 117, 86, 127, 114).
- Models: MACE-Q SHA256
  `f60368bbd918fa1b05f658381d153b4ae8742068ffaa7a79398aaa68267af452`;
  MACELES-Q SHA256
  `176cb5ccddebe7a6ad1fb16adc484bcfe3069574b097e2833061cd61ff3ef2af`.
- Energy offsets are charge-specific and calibrated on validation only.
  Absolute energies across different Q are not compared as formation energies.
- Reference labels are PBE+D3. These results test static interpolation across
  held-out distortion trajectories in one cell only; they do not show that a
  learned long-range term reproduces physical finite-size electrostatics.
- Raw metrics JSON and per-frame predictions are preserved beside this report.
