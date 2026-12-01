# C1 two-seed fixed-cell results

Updated 2026-11-21. Both from-scratch baseline architectures were trained on the same frozen split with seeds 42 and 43; both held-out evaluation arrays completed with exit code 0. The common test split SHA256 is `7a9070f1abe0506ebfa1a0dbc033cda8f8ccec246805ad3ef2a5af85654e6826`. This remains a trajectory-disjoint single-point test in one 59-atom V_Sb1 cell. Each charge's held-out score contains frames from only two complete distortion trajectories, so the many frames are correlated and do not provide a large independent-structure sample.

## Held-out ranking and selection by charge

| Model | q | N | Spearman seed42 | Spearman seed43 | Force RMSE seed42 (eV/Å) | Force RMSE seed43 (eV/Å) | Selection regret seed42 (eV) | Selection regret seed43 (eV) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MACE-Q | -3 | 79 | 0.999 | 0.990 | 0.0299 | 0.0355 | 0.0000 | 0.0000 |
| MACE-Q | -2 | 117 | 0.963 | 0.992 | 0.0207 | 0.0247 | 0.0037 | 0.0010 |
| MACE-Q | -1 | 86 | 0.999 | 0.999 | 0.0273 | 0.0327 | 0.0000 | 0.0000 |
| MACE-Q | +0 | 127 | -0.112 | -0.159 | 0.0800 | 0.0883 | 0.2515 | 0.2525 |
| MACE-Q | +1 | 114 | -0.057 | -0.160 | 0.1242 | 0.1302 | 0.5884 | 0.5884 |
| MACELES-Q | -3 | 79 | 0.996 | 0.994 | 0.0279 | 0.0271 | 0.0000 | 0.0000 |
| MACELES-Q | -2 | 117 | 0.994 | 0.999 | 0.0198 | 0.0182 | 0.0017 | 0.0000 |
| MACELES-Q | -1 | 86 | 0.998 | 0.999 | 0.0245 | 0.0243 | 0.0000 | 0.0000 |
| MACELES-Q | +0 | 127 | -0.123 | -0.115 | 0.0814 | 0.0862 | 0.2515 | 0.2515 |
| MACELES-Q | +1 | 114 | -0.137 | 0.045 | 0.1221 | 0.1314 | 0.5120 | 0.5884 |

## Interpretation

- On the exact same held-out trajectories, the aggregate q=0 failure repeats across both initializations, but the per-trajectory audit localizes it to D_-40: its ranking is negative and its candidate regret is about 0.150 eV. The other held-out q=0 trajectory, D_50, is ranked almost perfectly and has at most 1 meV regret. This is split-specific, not evidence that all neutral structures are misranked.
- At q=+1, both held-out trajectories are difficult on this split: ranking correlations range from −0.242 to +0.121 across the four model runs, with regret from 0.301 to 0.588 eV. The conclusion is specific to these held-out paths; the independent split below changes it.
- Whole-test candidate selection remains poor: q=0 regret is about 0.252 eV in both seeds and both architectures, even though D_50 alone is selected accurately. That larger whole-test regret includes the model's relative energy error between the two held-out trajectories. At q=+1 the regret is 0.588 eV for MACE-Q in both seeds and 0.512–0.588 eV for MACELES-Q.
- Thus seed43 confirms the seed42 q=0/+1 failure mode on the primary split, not an overall architecture winner or a generalization failure. q=−3…−1 performance is also seed-dependent in energy calibration; see the [full six-run table](C1_COMPARISON.md).
- The test contains all five charges in training and validation, so it tests unseen distortion trajectories at fixed charge. It holds out only two trajectories per charge and does not test leave-one-charge-out transfer, V_Se transfer, supercell-size transfer, relaxed minima, finite-size corrections, or charge localization. The selection metric is only the lowest-energy choice among held-out single-point frames.
- Validation-offset-corrected per-charge errors are calibration diagnostics, not charged-defect formation energies or transition levels. Cross-charge thermodynamics still needs chemical potentials, electron reference, and finite-size convention.

## Held-out trajectory audit for q=0/+1

| q | Held-out trajectory | Frames | Spearman range across both architectures/seeds | Selection-regret range (eV) |
|---:|---|---:|---:|---:|
| 0 | D_-40 | 85 | −0.348 to −0.293 | 0.1498–0.1502 |
| 0 | D_50 | 42 | 0.984 to 1.000 | 0.0000–0.0010 |
| +1 | D_-20 | 61 | −0.242 to 0.004 | 0.5120–0.5884 |
| +1 | D_-30 | 53 | −0.137 to 0.121 | 0.3006–0.4796 |

## Independent trajectory split

A second trajectory-disjoint split was trained and evaluated for both
architectures at seeds 42 and 43 (training `33260322_[0-3]`, evaluation
`33260323_[0-3]`). Unlike the primary split, its test set ranks q=0 strongly
for all four fits (Spearman 0.989–0.998; whole-test regret 0 eV), and q=+1
strongly (0.925–0.957; regret 0–0.0003 eV). The hardest individual paths are
q=0/D_20 (up to 0.0028 eV regret) and q=+1/D_-10 (0.0008–0.0201 eV,
depending on model family and seed).

The q=0/+1 ranking and selection failures from the primary split do not
reproduce on split 2. Treat the contrast as strong trajectory/split
sensitivity. Neither result establishes a broad architecture advantage:
each split holds out only two paths per charge from the same 66-trajectory
pool, and both tests remain fixed-cell, same-charge-per-charge evaluations.
The split-specific metrics and per-trajectory audit are in
[`C1_INDEPENDENT_SPLIT_AUDIT.md`](../c1_split_audit/C1_INDEPENDENT_SPLIT_AUDIT.md);
they are intentionally not pooled.

## Provenance

Primary-split training jobs: seed42 `33260051_0/_1`; seed43 `33260217_0/_1`. Held-out jobs: seed42 `33260145_0/_1`; seed43 `33260218_0/_1`. All metrics/predictions and final models are preserved in `results/c1_seed42/` or `results/c1_seed43/`. Split-2 models, metrics, and predictions are preserved in `results/c1_split2/`; all corresponding local and Rockfish SHA256 hashes match.

The separate seed42 direct-readout ablation is summarized in [READOUT_ABLATION.md](../c1_readout_seed42/READOUT_ABLATION.md). Polar seed42 has now completed its primary-split held-out evaluation; see [the separate Polar result](../c1_polar_seed42/POLAR_C1_RESULTS.md). It remains outside the two-seed MACE/MACELES comparison because it has only one initialization and no second trajectory split.
