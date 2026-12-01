# C1 independent trajectory split protocol

Status: complete. Training array `33260322_[0-3]` and held-out evaluation
array `33260323_[0-3]` completed with exit code 0. The four final model files,
metrics files, and prediction files were copied locally and their SHA256
hashes match the corresponding Rockfish files. Two earlier launch attempts
failed before training during node-specific module initialization; those
arrays were recorded as failed preflights, their dependent evaluations were
canceled, and the module setup was hardened before resubmission. They produced
no training outputs.

## Why add a split

The first frozen test split contains only two whole distortion trajectories per charge. Two training seeds on the same two trajectories show initialization sensitivity, not structural-split uncertainty. A second test split will probe new trajectories while preserving the original train/valid/test protocol.

## Selection and split

- Source: same 66 converged V_Sb1 PBE+D3 trajectories; same force filter and trajectory-level grouping.
- Test and validation sizes: two complete trajectories per charge each.
- Split seed: `20261122`.
- Test trajectories are disjoint from the first C1 test trajectories for all five charges. The candidate seed `20261121` was rejected before training because q=+1 repeated D_-30; selection was based only on path overlap, not model performance.
- Split counts: train 2,421 frames, validation 556, test 492 frames. Each charge has two held-out trajectories in the new test set.

| q | First test trajectories | Split-2 test trajectories |
|---:|---|---|
| −3 | D_60, Unperturbed | D_-30, D_-50 |
| −2 | D_-40, D_-20 | D_-10, D_30 |
| −1 | D_20, D_10 | D_-10, D_-20 |
| 0 | D_-40, D_50 | D_-20, D_20 |
| +1 | D_-20, D_-30 | D_-10, D_0 |

`split_manifest.json` records source OUTCAR hashes, trajectory assignments, and generated file hashes. Train/valid/test SHA256 values are:

- train: `734a14de824192896c532043a03ff5d83fe1b2f28c10daff63f0de0195be45e4`
- valid: `cf34802ce04cb41630e0d9bdafe7fe137bb4acca078053ba2149c4af51dbc1f0`
- test: `f96b3bd70efa223d083ac509dc0870e83109837b9fc756fc1401637ee2f15f39`

Reproduce the split from the workspace root with ASE 3.29.0 and NumPy 1.26.4:

```bash
.venv/bin/python review/charged_defect_campaign_20261120/prepare_heldout_dataset.py \
  projects/polar_benchmark/data/1_FM_benchmark/V_Sb1/DFT_PBE \
  review/charged_defect_campaign_20261120/data/split_seed_20261122 \
  --seed 20261122
```

## Models and comparison

Fit the same global-Q MACE and MACELES architectures used in C1, each at seeds 42 and 43. Train and validate only on split-2 data; keep every split-2 test trajectory untouched until held-out evaluation. Do not add readout or Polar variants here until their first results justify the compute. This is an independent-structure check, not a leave-one-charge-out or defect-type-transfer test.

The staged Slurm workflow is `run_c1_split2.slurm` followed by
`evaluate_c1_split2.slurm` with an `afterok` dependency. Final training job ID:
`33260322`; held-out job ID: `33260323`. See `source_lock.json` for the failed
preflight IDs, final script hashes, model hashes, and held-out output hashes.

The second-split evaluations are copied locally. The audit was generated with
`summarize_c1_split_stability.py`; see
`results/c1_split_audit/C1_INDEPENDENT_SPLIT_AUDIT.md` and its adjacent CSVs.
Keep the two test splits separate; do not pool their correlated frames into a
single score.

## Completed results and interpretation

On split 2, all four models rank the q=0 held-out frames strongly
(Spearman 0.989–0.998; whole-test selection regret 0 eV) and q=+1 strongly
(Spearman 0.925–0.957; regret 0–0.0003 eV). The largest q=0 per-trajectory
regret is 0.0028 eV on D_20. At q=+1, D_-10 is the harder path: its regret is
0.0008–0.0126 eV for MACE-Q and 0.0126–0.0201 eV for MACELES-Q across seeds; D_0 is
ranked nearly perfectly.

The primary split's q=0/+1 aggregate ranking failures therefore do not
reproduce on this independent held-out path set. The result is strong
trajectory/split sensitivity, not a general failure of either architecture
or evidence that one family wins. Each split still holds out only two paths
per charge from the same 66-trajectory source pool; cross-charge, defect-type,
and supercell-size transfer remain untested. Split-specific metrics and
per-path regret must remain separate, and q=0's split-2 validation-offset
energy MAE remains about 0.16–0.27 eV despite strong within-charge ranking.
