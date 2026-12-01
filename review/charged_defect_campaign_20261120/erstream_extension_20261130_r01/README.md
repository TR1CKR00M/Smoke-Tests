# ERStream charged-defect comparison

This is an additive extension of the frozen C1 charged-defect campaign. The
existing 1,340-row complete matrix and its figures remain unchanged. The new
ER results are recorded in versioned tables and a separate four-row figure
package.

## Research question

Compare charge-aware MACE-ER and DPA4C-ER architectures with the existing MACE
foundation, POLAR, categorical-Q, and MACELES-Q models on the same Sb2Se3
charged-defect inputs. ERStream is the execution engine; it does not change a
potential's weights or energy function. It streams the local network around a
global electrostatic solve, then rematerializes activations for forces and
electrical response. The related MACE-ER and DPA4C-ER models define the learned
potential being evaluated.

## Frozen comparison inputs

Use the primary C1 split from
`../data/split_seed_20261120/` only. The byte hashes are identical to the
previous C1 training inputs:

| Split | Frames | SHA256 |
|---|---:|---|
| train | 2,261 | `54e42e2bb822ba5baab7abb5b567a4faad8e2cef10951554a3b8cd62c7f3e879` |
| valid | 685 | `db7eac83baa0c5f2159a153d835dbc41c8037e5dee7d3301b6302f253a29f08d` |
| test | 523 | `7a9070f1abe0506ebfa1a0dbc033cda8f8ccec246805ad3ef2a5af85654e6826` |

The primary split has all five charge states in every partition. It is a
same-charge held-out test, not a charge-state-transfer test. Figure 1
relaxations reuse the existing 67-start matrix (13 distortions for each
charge, plus `Unperturbed` and `Rattled` at q=-3) and preserve failed
relaxations.

## Model arms

| Arm | Initialization | Architecture | Seeds | Intended interpretation |
|---|---|---|---|---|
| MACE-ER-T1 | scratch | 1 MACE interaction, 32 channels, 6 Å cutoff; learned charge head and PME | 42, 43 | compact one-hop charge-aware MACE |
| MACE-ER-T2 | scratch | 2 MACE interactions, 32 channels, 4 Å cutoff per hop; learned charge head and PME | 42, 43 | compact two-hop charge-aware MACE (effective 8 Å receptive field) |
| OMAT-0-Medium → MACE-ER | foundation fine-tune | OMAT medium MACE backbone, fresh charge head, joint update | 42, 43 | foundation-initialized ER specialist; not the paper's compact T1/T2 checkpoint |
| DPA4C-ER | scratch | DeePMD DPA4C plus learned charges and PME | 42, 43 | cross-backbone charge-aware comparator |

Fine-tuning uses the same direct foundation-to-target procedure as the local
MACE-POLAR C1 arm: primary C1 train/validation data, seed-specific initialization,
joint energy/force training at learning rate 1e-4. The new MACE-ER charge head
starts at charge scale 0.01. No author ER checkpoint was present in the
official source repositories at the pinned commits, so these are transparent
retraining/adaptation experiments, not reproductions of the preprint's water
or protein checkpoints.

The pinned MACE trainer's single-GPU path logs the configured patience message
but does not break the epoch loop (`exit_now` is only set for distributed
training). These jobs therefore run through the configured 100 epochs. The
trainer saves checkpoints when validation loss improves and exports the latest
saved checkpoint after training, so the evaluated model is the best saved
validation-loss checkpoint rather than an arbitrary final-epoch weight.

Every model is evaluated against the same held-out primary C1 test set and the
same Figure 1 starts. Energy offsets are fitted on validation only and
separately by charge. Report energy MAE, force-component RMSE, within-charge
Spearman ranking, minimum-selection regret, charge-sum constraint, relaxation
convergence, and DFT-ground-state RMSD. A model-produced pair-response/Born
tensor is not physically validated here: the VASP inputs do not include
DFPT/Born labels or a dielectric response reference. Report only numerical
availability and internal consistency when a compatible ERStream runtime is
available.

To make the foundation comparison direct, evaluate MACE-MH-1, MACE-MPA-0-
Medium, MACE-OMAT-0-Medium, and zero-shot MACE-POLAR-1-M on that exact same
held-out split. The zero-shot rows expose the effect of their pretrained
representation before target adaptation; compare OMAT-0-Medium zero-shot
directly with the OMAT-initialized MACE-ER fine-tune.

## Source versions

- Preprint: [arXiv:2611.37665](https://arxiv.org/abs/2611.37665)
- ERStream: [AM3GroupHub/ERStream](https://github.com/AM3GroupHub/ERStream),
  source commit `85cf47f54233f315a6e00b4203c6c11963f87c81`
- MACE-ER: [AM3GroupHub/mace-er](https://github.com/AM3GroupHub/mace-er),
  source commit `d0403b1c7e2b416d946c7e5922b0272069f930ff`
- DPA4C-ER: [AM3GroupHub/deepmd-lr](https://github.com/AM3GroupHub/deepmd-lr),
  source commit `36ab5ca72933c2970f1c116bd14189acd63317cb`

The separate MACE-ER environment is Python 3.11.9, PyTorch 2.8.0+cu128,
mace-torch 0.3.15, Toolkit-Ops 0.5.0 and Warp 1.17.0; the allocated node is
an NVIDIA L40S. Rockfish's CUDA module puts its driver stub library on
`LD_LIBRARY_PATH`; Warp then cannot resolve the GPU even though PyTorch sees
it. The Slurm launchers remove only the `/stubs` path before importing Warp.
The first six-task attempt failed before optimizer updates because of that
stub; the corrected re-run is recorded in `experiment_status.tsv`. The
original C1 MACE environment remains unchanged.

The published ERStream package uses Python 3.12 for its MACE path and CUDA 13
for its tested optimized execution. The pinned DeepMD-LR DPA4C-ER source
supports Python 3.11–3.13 and PyTorch 2.11; its uncompressed model path can use
CUDA through Torch and PME even though the stock DeepMD wheel has CPU-only
operators. DPA4C-ER GPU training and evaluation ran in a separate pinned
environment; the optimized native ERStream DPA build was not evaluated.

The first DPA conversion attempt exposed that the official converter reads ASE
calculator labels, while these frozen extxyz files store labels as
`REF_energy`/`REF_forces`. That coordinate-only conversion was discarded before
training. The corrected preparation reattaches the original values through an
ASE `SinglePointCalculator`; the final train/valid/test datasets each contain
energy and force arrays for all 2,261/685/523 frames, and the arrays were
checked for shape and finite values.

## Status

All four ER model families—MACE-ER-T1, MACE-ER-T2, OMAT-initialized MACE-ER FT,
and DPA4C-ER—have two completed seeds. All eight checkpoints have held-out
predictions, Born-response support diagnostics, and the complete 67-start
relaxation grid on Rockfish L40S. T1 seed 42 has one relaxation that did not
converge within 200 BFGS steps. Both T2 seeds have the same failed
`q=+1,D_-60` start, with very large negative predicted energies. T1 seed 43,
both FT seeds, and both DPA4C-ER seeds converged all 67 starts. The extension
matrix preserves all 1,340 original points and adds 536 ER points; 533 added
relaxations converged and the three failures remain explicit. The regenerated
PNG, PDF, and SVG Figure 1 extension includes all four model groups.

T1 and DPA4C-ER returned finite pair-response/Born tensors for five 59-atom
held-out structures per seed. Their charge-sum and acoustic-sum residuals
passed numerical sanity checks; no reference Born tensors exist in C1, so
these are not physical-accuracy results. The pinned MACE-ER Born routine
supports only one-hop charge heads, so T2 and the two-layer OMAT FT seeds are
marked unsupported by that engine operation. This architecture support limit
does not imply inaccurate electrical response.

## Final artifacts

- Full comparison and interpretation: [COMPARATIVE_ANALYSIS.md](COMPARATIVE_ANALYSIS.md)
- Architecture and provenance table: [ARCHITECTURE_COMPARISON.md](ARCHITECTURE_COMPARISON.md)
- Complete Figure 1: [PNG](figures/yile_fig1_er_complete_all_models.png), [PDF](figures/yile_fig1_er_complete_all_models.pdf), [SVG](figures/yile_fig1_er_complete_all_models.svg)
- Complete 1,876-point matrix: [CSV](tables/YILE_FIG1_ER_COMPLETE_POINT_MATRIX.csv)
- Held-out family metrics: [CSV](tables/HELDOUT_ARCHITECTURE_FAMILY_SUMMARY.csv)
- Relaxation family metrics: [CSV](tables/RELAXATION_ARCHITECTURE_FAMILY_SUMMARY.csv)
- Electrical-response status and diagnostics: [CSV](tables/ELECTRICAL_RESPONSE_DIAGNOSTICS_SUMMARY.csv)
- Per-seed training, evaluation, and relaxation tracker: [experiment_status.tsv](experiment_status.tsv)
- SHA-256 inventory for the extension artifacts: [SHA256SUMS.txt](SHA256SUMS.txt)

Model weights, original `.xyz`/`.extxyz` structures, and full training logs
remain on Rockfish; local tables contain checkpoint hashes and compact
reproducibility artifacts rather than those large files.
