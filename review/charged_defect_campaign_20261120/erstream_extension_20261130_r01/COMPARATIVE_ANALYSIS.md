# ERStream / MACE-ER comparison on charged Sb₂Se₃ defects

## Scope

This report extends the frozen C1 charged-defect benchmark with the model
architectures named in the ERStream preprint. It compares the reported
execution method and learned potentials with the existing MACE foundation,
POLAR, categorical-charge MACE, and MACELES-Q results. All new arms use the
same train, validation, and held-out test split; split hashes and source pins
are recorded in [README.md](README.md) and
[environment_manifest.json](environment_manifest.json).

The preprint introduces ERStream as a tiled GPU execution engine. It is not a
checkpoint or a new potential family: the method drops local neural activations
before the global electrostatic solve, then rematerializes them tile by tile to
evaluate forces and electrical response while keeping activation memory bounded
by the tile. MACE-ER and DPA4C-ER are the learned-charge potentials it executes.
The preprint reports scale results for one-layer MACE-ER on B200 and RTX 5090,
and a multi-GPU MACE-ER-T2 force-call result for a solvated protein; those
hardware claims are not measured by this defect benchmark. ([Preprint](https://arxiv.org/abs/2611.37665),
[ERStream source](https://github.com/AM3GroupHub/ERStream))

## Architecture comparison

| Model | Backbone and locality | Charges and long-range term | Benchmark role |
|---|---|---|---|
| MACE-MH-1 / MPA-0-Medium / OMAT-0-Medium | General pretrained MACE; two interaction layers and 6 Å cutoff | No learned atomwise charge head or explicit PME in these baselines | Foundation zero-shot controls; OMAT also initializes the direct ER fine-tune |
| MACE-POLAR-1-M | Pretrained two-layer PolarMACE | Charge-constrained polar/field model | Closest pretrained charge-aware MACE control; also has the existing C1 FT arm |
| MACE-Q / MACELES-Q | Target-trained MACE or MACELES with graph-level charge conditioning | No explicit projected-charge PME; MACELES latent charge sum is unconstrained | Existing charge-conditioned C1 baselines |
| MACE-ER-T1 | Compact 32-channel, one interaction, max angular order 1, correlation 3, 8 radial basis functions, 6 Å local cutoff | Learned raw charges, exact total-charge projection, one-hidden-layer SiLU charge head, 16³ PME/Ewald mesh (`α=0.4`) | New scratch-trained one-hop ER architecture |
| MACE-ER-T2 | Compact 32-channel, two interactions, 4 Å per hop (8 Å receptive reach), max angular order 1, correlation 3, 8 radial basis functions | Learned raw charges, exact total-charge projection, copied MACE readout charge head, 16³ PME/Ewald mesh (`α=0.6`) | New scratch-trained two-hop ER architecture |
| OMAT → MACE-ER FT | OMAT-0-Medium backbone, two layers, with new charge head and PME | Joint target fine-tuning on the frozen C1 train/validation set | Tests foundation transfer into an explicit charge-aware model |
| DPA4C-ER | DeePMD DPA4C descriptor (32 channels, `lmax=2`, 5.5 Å cutoff, Bessel basis with 16 radial functions and 4 radial modes); SiLU fitting layers [128,128,128] | Shared-descriptor charge head [64,64], total-charge projection, periodic 16³ PME/Ewald mesh (`α=0.5`) | Independent non-MACE architecture, trained on the same C1 split with charge-spin descriptor embedding disabled |
| ERStream | No model weights or energy function | Rematerializes local activations around global solve | Execution engine; it does not change the trained potential |

MACE-ER therefore differs from the earlier short-range MACE foundation
checkpoints in both training scope and physics: it is a compact target-trained
network with a learned charge field, exact charge projection, and explicit
long-range electrostatics. The pretrained foundation checkpoints contain
broader learned representations but do not become charge-aware simply because
they use MACE. POLAR-1-M is the closer pretrained comparator. DPA4C-ER changes
the local representation family as well as adding charge-aware electrostatics;
it is not a MACE variant. Official descriptions are available in the
[MACE-ER](https://github.com/AM3GroupHub/mace-er) and
[DeepMD-LR](https://github.com/AM3GroupHub/deepmd-lr) repositories.

## Evaluation protocol

- Freeze the original C1 train/validation/test split and test every new model
  against the same 523-frame held-out set. Energy offsets are learned from
  validation only, separately by charge.
- Train two seeds (42 and 43) for each new family. The two paper MACE-ER
  architectures are trained from scratch; the OMAT arm starts from the exact
  OMAT-0-Medium foundation checkpoint and adds a fresh ER charge head; DPA4C-ER
  is trained from scratch.
- Report held-out force-component RMSE, validation-offset-corrected energy
  MAE, within-charge candidate regret, charge-sum error, and full Figure 1
  relaxation coverage, convergence, same-distortion RMSD, and global-ground-
  state hit rate. The full relaxation grid overlaps the benchmark training and
  validation data and is not a held-out relaxation score.
- The C1 labels contain no DFPT Born tensors or dielectric reference. Born
  calculations are therefore recorded as availability and internal numerical
  checks only, never as physical response accuracy.

## Results

Final seed-level and family-level metrics are generated in
`tables/HELDOUT_ARCHITECTURE_METRICS.csv`,
`tables/HELDOUT_ARCHITECTURE_FAMILY_SUMMARY.csv`, and
`tables/RELAXATION_ARCHITECTURE_FAMILY_SUMMARY.csv`. The full 1,876-point
matrix, including per-seed outcomes and failed relaxations, is
`tables/YILE_FIG1_ER_COMPLETE_POINT_MATRIX.csv`. All four ER model families
now have two completed seeds, held-out evaluations, response-support
diagnostics, and 67-start relaxation runs.

### Completed MACE-ER scratch arms

Both T1 and T2 have two completed seeds, held-out predictions, and 67-start
relaxation outputs per seed.

| Family (two-seed mean ± SD) | Force RMSE (eV/Å) | Energy MAE (eV) | Held-out candidate regret (eV) | Relaxed DFT ground-state hits / 67 | Mean relaxed candidate regret (eV) |
|---|---:|---:|---:|---:|---:|
| MACE-ER-T1 | 0.09237 ± 0.00479 | 0.59098 ± 0.00742 | 0.42979 ± 0.00788 | 20.5 ± 6.4 | 0.44845 ± 0.06077 |
| MACE-ER-T2 | 0.08964 ± 0.00001 | 0.49694 ± 0.02763 | 0.09115 ± 0.01526 | 16.5 ± 0.7 | 0.88501 ± 0.35649 |
| OMAT → MACE-ER FT | 0.06164 ± 0.00121 | 0.39017 ± 0.00797 | 0.06603 ± 0.00241 | 20.0 ± 2.8 | 0.20051 ± 0.25211 |
| DPA4C-ER | 0.09818 ± 0.00918 | 0.58314 ± 0.00839 | 0.12096 ± 0.07883 | 8.5 ± 3.5 | 0.82986 ± 0.26221 |

On this same-charge held-out split, T2 lowers the average force error slightly
and improves energy MAE and candidate regret relative to T1. That ranking does
not carry over to the separate relaxation comparison: T2 has fewer DFT
ground-state hits and a higher mean relaxed-candidate regret, with substantial
seed spread in the latter. Both T2 seeds also fail the same q=+1, D_-60 start:
the predicted energy diverges to large negative values within 200 BFGS steps.
This point stays visible as a failed relaxation and is excluded from relaxed
energy minima.

All eight trained checkpoints completed the 67-start relaxation grid. DPA4C-ER
converged all 67 starts in each seed. The OMAT-initialized MACE-ER fine-tune
also converged all 67 starts in both seeds; its mean relaxed candidate regret
was 0.20 eV, with large seed spread (0.25 eV SD). For every checkpoint, only
66 of 67 starts have a valid same-distortion DFT reference pair because the
`q=+1, D_-60` reference did not meet the required VASP ionic-relaxation
accuracy. The global-DFT-hit count uses all 67 starts as its denominator.

### OMAT foundation fine-tuning

Both MACE-ER FT seeds start from the same OMAT-0-Medium checkpoint, add a fresh
charge head, and are jointly fine-tuned on the frozen C1 train/validation
split. On the held-out test, the two-seed mean force RMSE is 0.06164 eV/Å and
the validation-offset-corrected energy MAE is 0.39017 eV. Compared with OMAT
zero-shot on this same split (0.11271 eV/Å and 0.34040 eV), fine-tuning lowers
the force error but does not improve the energy MAE. The held-out minimum
selection regret is 0.06603 eV for the FT family versus 0.03902 eV for OMAT
zero-shot. This is a mixed result rather than an overall transfer win. The
FT family has 20.0 ± 2.8 global-DFT hits among the 67 relaxation starts and a
0.20051 ± 0.25211 eV relaxed-candidate regret. Those relaxations overlap the
benchmark training/validation structures and are not a blind test.

Both DPA seeds completed the same 67-start grid with all 67 BFGS relaxations
converged per seed. This stability does not imply good ground-state selection:
the two-seed mean is 8.5 global-DFT hits, or 12.7% of starts, and the mean
relaxed-candidate regret is 0.83 eV. The held-out single-point ranking result
is better than T1's mean regret but worse than T2's; the relaxation ranking is
weaker than both compact MACE-ER arms.

DPA4C-ER returned finite Born/pair-response tensors for five 59-atom
held-out frames per seed (one per charge). The maximum charge-sum error across
those samples is 2.44×10⁻¹⁵ e and the maximum acoustic-sum-rule residual is
7.55×10⁻¹⁵ e; peak allocated memory is about 100.9 MiB. The numerical output
uses the DeepMD-LR native partitioned backward path. As for T1, this is a small
diagnostic sample without DFPT labels, not a physical-accuracy or large-system
scaling validation.

### Foundation comparisons already on the same held-out split

For context, the held-out force RMSE / energy MAE / candidate regret (all eV
units except force, eV/Å) are: MACE-MH-1 0.10258 / 0.30859 / 0.01673;
MACE-MPA-0-Medium 0.10609 / 0.38254 / 0.09030; MACE-OMAT-0-Medium 0.11271 /
0.34040 / 0.03902; zero-shot MACE-POLAR-1-M 0.63572 / 0.79198 / 0.08665;
and the existing C1-fine-tuned POLAR model 0.04725 / 0.20119 / 0.07155.
These foundation energy numbers use charge-specific validation offsets but
retain a different pretrained energy reference and training domain; they are
comparison diagnostics on C1, not formation-energy accuracy.

The existing two-seed categorical-charge baselines score MACE-Q 0.07532 ±
0.00386 / 0.46562 ± 0.02584 / 0.16855 ± 0.00023 and MACELES-Q 0.07418 ±
0.00327 / 0.49018 ± 0.01820 / 0.16051 ± 0.01056. Each triple is force RMSE /
offset-corrected energy MAE / held-out candidate regret. These models condition
on total charge but do not have the projected-atomic-charge PME mechanism of
ER. The separately reported MACE-Q-readout and MACELES-Q-readout checkpoints
are single-seed metrics; the continuous-charge leave-one-charge-out (LOCO)
families belong to a different transfer split and should not be mixed into the
same-charge primary summary.

### Electrical-response support and numerical checks

Both T1 seeds produced finite pair-response/Born tensors for five 59-atom test
frames per seed (one per charge state). Across those frames, charge-sum errors
were at most 2.44×10⁻¹⁵ e and acoustic-sum-rule residuals at most
7.99×10⁻¹⁵ e; peak allocated GPU memory was about 30.6 MiB. Both DPA4C-ER seeds
also produced finite tensors for five 59-atom test frames per seed, with charge
sum error at most 2.44×10⁻¹⁵ e, acoustic residual at most 7.55×10⁻¹⁵ e, and
peak allocated GPU memory about 100.9 MiB. These numerical checks do not
establish physical response accuracy or large-system memory scaling.

The pinned MACE-ER engine refuses the T2 Born path because its implementation
supports only a one-hop local charge head for this operation; T2 has two
interaction layers. The documented full-Jacobian route would also require a
cell edge above 16 Å for this two-hop model, while the C1 cell's shortest edge
is about 11.45 Å. The OMAT-initialized two-layer model shares that restriction;
both FT seeds are recorded as unsupported by the current response engine.
These are engine and cell-size support limits, not negative physical-accuracy
results. DPA4C-ER computes response through the DeepMD-LR native partitioned
backward path. The response summary records status for every model family.

## Interpretation limits

1. Exact charge conservation does not establish correct local charge
   distribution.
2. The C1 set is one defect, one periodic cell, and one frozen split. These
   results do not establish charge-state transfer, cell-size transfer, or
   formation-energy accuracy.
3. The relaxation grid includes starts from the frozen C1 data. Relaxed
   profiles compare the models under the same established protocol; they are
   not blind test predictions.
4. No Rockfish result reproduces the preprint's B200/RTX 5090 scale or
   multi-GPU protein benchmark. The current calculations use a single L40S for
   these small defect tests.
5. The new ER results are retraining/fine-tuning on C1; no author ER checkpoint
   was available at the pinned source revisions.

## Complete Figure 1 extension

The additive Figure 1 package is available as PNG, editable PDF, and SVG in
`figures/yile_fig1_er_complete_all_models.*`; the final panel row compares the
two MACE-ER scratch architectures, OMAT-initialized MACE-ER fine-tune, and
DPA4C-ER. The full 1,876-row point matrix keeps all 1,340 original rows and
adds 536 rows for the eight new checkpoints. Of these added relaxation starts,
533 converged and three failed: one T1 seed-42 start and the same
`q=+1, D_-60` start in both T2 seeds. The failures remain explicit in the
matrix and figure rather than being dropped.
