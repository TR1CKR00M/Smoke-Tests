# Charged-defect MLIP campaign: D0 gate and execution plan

This is an additive, review-only campaign package. It does not alter the raw
benchmark data or publish results to GitHub. As checked on 2026-11-21, Smoke-Tests
PR [#23](https://github.com/TR1CKR00M/Smoke-Tests/pull/23) is open and states
that it consolidates the work from [#20](https://github.com/TR1CKR00M/Smoke-Tests/pull/20),
[#21](https://github.com/TR1CKR00M/Smoke-Tests/pull/21), and
[#22](https://github.com/TR1CKR00M/Smoke-Tests/pull/22); those three PRs now
display Closed. The posted comment remains visible on Polar_bench_test
PR [#3](https://github.com/TR1CKR00M/Polar_bench_test/pull/3). PR #23 still
leaves the canonical home for new Polar results to Yile, with `Polar_bench_test`
as the suggestion.

## Current result snapshot

The primary C1 split, direct embedding-readout ablation, seed43 fits, and an
independent trajectory split have completed held-out evaluation. The primary
split showed q=0/+1 ranking failures across seeds, but those failures did not
reproduce on split 2: all four split-2 MACE-Q/MACELES-Q models ranked those
charges strongly. Treat this as substantial trajectory/split sensitivity;
each split holds out only two paths per charge, so neither an overall model
winner nor broad transfer is established. Polar's first four-hour fit timed out; the continuation and held-out
evaluation later completed. Its one-seed result is in
[POLAR_C1_RESULTS.md](results/c1_polar_seed42/POLAR_C1_RESULTS.md). Optional
TorchScript compilation failed for an `o3.Irreps` annotation; the raw `.model`
file loaded successfully for inference.
See the [seed42 baseline report](results/c1_seed42/PRELIMINARY_RESULTS.md),
[readout ablation](results/c1_readout_seed42/READOUT_ABLATION.md), and
[combined comparison](results/c1_combined/C1_COMPARISON.md),
[two-seed and split-sensitivity summary](results/c1_combined/MULTI_SEED_RESULTS.md),
[independent split protocol/results](GROUP_SPLIT_2_PROTOCOL.md). Metrics,
per-frame predictions, final models, and training outputs are archived beside
those reports.

The no-new-DFT leave-one-charge-out campaign is complete: all 20 fits in
`33260438` and all 20 four-path evaluations in `33260492` exited 0. Model,
metrics, and prediction hashes match Rockfish for all 20 runs. The initial
two-path evaluation `33260439` was cancelled before starting. See the
[charge-transfer results](results/c1_charge_transfer/summary/CHARGE_TRANSFER_RESULTS.md)
and adjacent per-charge and per-trajectory CSVs.

## Evidence and current roadmap

The strategic roadmap is [the diagnostics-to-multiscale plan](../2026-11-20-roadmap-charged-defect-mlip.md).
The executable campaign status is in [ROADMAP_AND_STATUS.md](ROADMAP_AND_STATUS.md).
Use [CLAIM_EVIDENCE_MATRIX.tsv](CLAIM_EVIDENCE_MATRIX.tsv) to trace claims to
their data and outputs, and [GAP_REPORT.md](GAP_REPORT.md) for verified,
provisional, and missing gates. `summarize_c1_runs.py` produces a compact
multi-seed comparison from each run's `metrics.json`; it refuses to compare
different held-out split hashes.
The planned neutral defect-pair diagnostic is specified in
[D2_PROTOCOL.md](D2_PROTOCOL.md); it is intentionally marked not submitted
until the QE/VASP calibration passes.

## D0: dielectric image-term screen

Reproduce from the Smoke-Tests repository root:

```bash
python review/charged_defect_campaign_20261120/d0_makov_payne.py \
  projects/polar_benchmark/data/1_FM_benchmark/V_Sb1/DFT_PBE/neu/D_0/POSCAR_0 \
  --output review/charged_defect_campaign_20261120/d0_makov_payne.csv
```

The calculation uses the actual PBE V_Sb1 cell lengths from that POSCAR and
the published static Sb2Se3 tensors below. The orthorhombic cell is nearly
cubic (12.0572, 11.4465, 12.0598 Å). Because the POSCAR's crystallographic
axis-to-literature-axis mapping has not been independently verified, the
script evaluates all six diagonal-tensor permutations and reports their range.
It uses the dielectric-coordinate transform and converged Ewald sums for a
point charge plus uniform neutralizing background. Uniform 2x and 4x linear
cell scales are analytic 1/L screens, not extra DFT calculations.

### Gate result

For the Wang et al. 2022 static tensor, diag(85.64, 128.18, 15.00), the
Makov–Payne image correction in the actual approximately 12 Å cell is:

| Charge | Image term | Change when all cell lengths double |
|---:|---:|---:|
| −1 | 15.7–18.8 meV | 7.9–9.4 meV |
| −2 | 62.9–75.1 meV | 31.5–37.6 meV |
| −3 | 141.6–169.1 meV | 70.8–84.5 meV |

The independent PE-functional static tensor in Andriyevsky et al. 2025 gives
about 18.9–22.2, 75.4–88.9, and 169.7–200.1 meV for q=−1, −2, and −3 in the
same cell. This method sensitivity is itself a reason to treat D0 as a screen,
not a production correction. The high-frequency Wang tensor would give much
larger terms; it is relevant to vertical/electronic screening, not the default
for a fully relaxed thermodynamic formation energy.

**Decision:** G1 passes only for the high-charge states represented in the
current dataset (especially q=−3). Do not make cell-size transfer the paper's
main story. Keep D3 as a small diagnostic (20–30 PBE Gamma-point single
points) and retain D2 as a focused charged-defect-pair screening/benchmark.
For q=−1 alone, a broad size campaign is not justified by this leading term.
The final correction must use the actual dielectric tensor and relaxed cells
in an anisotropic Kumagai–Oba calculation; the screening calculation is not a
substitute for that workflow.

## Current evidence and gaps

- `projects/polar_benchmark/` is the Smoke-Tests snapshot. Its V_Sb1 PBE data
  include the q=−3, −2, −1, 0, +1 states; the 59-atom PBE geometry is the D0
  input above. All 67 PBE OUTCARs use the same key setup (spin-polarized PBE,
  IVDW=11, 350 eV cutoff, Γ-only, EDIFF=1e-5 eV, EDIFFG=−0.01 eV/Å); 66
  show both ionic convergence and normal job termination. Exclude
  `pl1/D_-60/OUTCAR_-60`, which has neither marker. Existing files include an
  MH-1 model, the Walsh charge-embedded MACE model, and two MACE fits, but no
  MACE-POLAR or MACE-LES checkpoint in this workspace.
- A deterministic split now exists in [split_manifest.json](split_manifest.json):
  2,261 train, 685 validation, 523 test frames from 66 converged, whole
  distortion trajectories; 19 high-force frames were excluded. Test/validation
  trajectories are stratified by charge and do not share frames or relaxation
  paths with train. The manifest records source and generated-file hashes.
- The current Polar_bench_test PR #3 reports a six-model grid and Polar
  fine-tuning, but the 67 V_Sb1 trajectories used for its fine-tuning overlap
  the benchmark's 67 initial structures. Its current RMSD summary is therefore
  an in-sample structural result, not a held-out generalization score. The
  subsequent campaign must split complete distortion trajectories before
  training and report held-out charge and defect tests separately.
- The local VASP OUTCARs do not contain a calculated dielectric tensor;
  `LEPSILON = F` means their printed `EPSILON=1.0` is only the default.
- Rockfish login works, but the checked home/scratch paths have no VASP binary
  or VASP module. Rockfish does provide QE 7.3.1 CPU; a neutral Sb2Se3
  VASP-to-QE PBE-D3 single-point calibration `33260083` failed before the QE
  task launched because Slurm timed out launching the MPI step. No calibration
  result is available. QE has distinct PAW
  energy references, so its results stay separate until cross-code force and
  relative-energy agreement is established.
- Rockfish's available `pytorch/2.4.1` module provides Torch 2.4.1+cu124. The
  logged-in account also has a user-site Torch 2.13.0 that
  shadows module packages and a mismatched torchvision, so the campaign venv
  disables user-site packages. Its pinned runtime is Torch 2.5.1+cu124 plus
  torchvision 0.20.1+cu124, with the matching CUDA 12.4 wheels. Both an
  exploratory Torch 2.4.1 smoke and the clean Torch 2.5.1 MACELES/Q smoke
  completed on an L40S. The Torch 2.5.1 run trained, saved, and evaluated a raw
  MACELES/Q checkpoint; its optional TorchScript compiled side artifact fails
  because `GenericJointEmbedding.specs` has mixed dictionary value types. The
  raw checkpoint is loadable for Python/ASE use, but no compiled artifact exists.
  The often-used `pytorch/2.10.0-b200-py3.11` module is absent. Do not use the
  stale SGE launcher under the local Walsh model folder.
- `les_fit` provides the MACE-LES training extension, but its examples do not
  demonstrate Sb/Se or total-charge conditioning. In the inspected upstream
  MACE revision, foundation-model-to-MACELES fine-tuning is marked xfail.
  The clean charge-conditioned, from-scratch compatibility smoke is complete:
  it confirms finite energy/forces and exposes LES latent charges, but the
  smoke reused one geometry across charge labels. Its latent-charge sum is
  unconstrained and must not be treated as a physical net-charge prediction.
  A global-Q feature conditions the network; it does not constrain the sum of
  learned LES charges.
- A one-epoch MACE/Q smoke also completed and showed that changing the
  categorical total-Q input changes the prediction. This is interface
  evidence only, not a held-out score.
- The official MACE-POLAR-1-M checkpoint loaded in periodic mode, produced
  charge sums equal to each requested Q, and finite energies/forces. On five
  charge-matched validation frames, force component RMSE was 0.68–1.37 eV/Å.
  Treat this as an OOD interface screen: the checkpoint was trained on
  molecular OMol25/omegaB97M-V data, and its absolute energies are incompatible
  with PBE pseudopotential energies.

## Campaign and gates

### C0 — freeze evidence and environments

1. Use this data inventory as source; copy raw inputs to a new immutable
   Rockfish campaign directory with SHA256 manifests. Do not overwrite the
   existing Polar runs or models.
2. Pin `ACEsuit/mace`, `les`, `les_fit`, MACE-POLAR, `graph_longrange`, Python,
   Torch, CUDA, and input splits. Register every checkpoint by path, source,
   SHA256, head, training lineage, and license.
3. Validate the split unit: a full ShakeNBreak distortion/relaxation trajectory
   stays entirely in train, validation, or test. Keep one held-out set fixed
   across models and seeds.

### C1 — held-out static benchmark (Rockfish GPU)

Compare on the same held-out geometries and charge states:

1. zero-charge-input MACE foundation baselines (MH-1, MPA-0/OMAT-0 where
   available);
2. Walsh's global-charge-embedded MACE specialist;
3. MACE-POLAR-1 zero-shot and three independently seeded fine-tunes;
4. MACE-LES from scratch with an explicit graph-level total-Q feature, only
   after the compatibility smoke and learned-charge audit pass;
5. pLES only if a reproducible implementation is available and its charged
   periodic-cell convention is pinned.

Report per-q force and energy errors, energy-ranking correlation, DFT ground
state hit/miss and miss penalty, local/global minimum-image RMSD, and charge
state/defect transfer. Never compare one in-sample score to one held-out score.
G2: reproduce the charge-embedded specialist on held-out data to the source
paper's scale before interpreting architectural differences.

### C2 — charge-localization audit

For representative held-out q=−3, −2, −1, 0, +1 structures, compare (a)
Polar's per-atom charge change and MACE-LES latent-charge response against
(b) DFT charge-density differences and integrated defect-neighborhood charge.
Preserve Bader/partitioning details and run inputs. The total system charge
label is not itself evidence that excess charge is spatially localized.

### C3 — D2 neutral defect-pair curve (DFT + models)

Use two opposite-charge pairs in the same composition and supercell, beginning
with the physically supported V_Se donor + V_Sb acceptor pair. Select charge
states with q_A + q_B = 0; do not assume a charge state without checking the
published transition levels. Sample 10–15 separations per pair (about 20–30
PBE Gamma-point single points), keeping identical cell, total charge, spin,
and structural protocol. Start from validated isolated-defect structures;
either constrain the defect centers during relaxation or use fixed-geometry
single points consistently. Add ~3 HSE points only after PBE convergence and
the level-of-theory audit. Compare relative binding curves, not unreferenced
absolute supercell energies. G3: an LR model is adopted for applications only
if held-out far-separation error is below 20% of the DFT interaction signal.

### C4 — D3 size diagnostic (small, secondary)

Embed matched small-cell q=0 and q=−2/−3 configurations in uniformly 2x and
4x cells and compute approximately 20–30 PBE Gamma-point single points. Keep
raw energies, aligned energy differences, and anisotropic Kumagai–Oba-corrected
values separate. Do not fit the DFT correction into the MLIP training target
without an explicit convention. This is a diagnostic figure/SI result, not a
full large-cell relaxation campaign.

## Rockfish submission gate

The training data, splits, source pins, and isolated environment are staged on
Rockfish. Torch 2.5.1 MACELES/Q, MACE/Q, and MACE-POLAR-1-M interface smokes
passed on L40S. The two MACE-Q/MACELES-Q seeds and independent trajectory split
have completed; Polar raw model has been written but held-out evaluation is
pending; QE cross-code calibration job 33260083 failed before task launch. These are
fixed-cell single-point fits; they do not establish charge, defect, or size
transfer. New PBE/HSE and charge-density jobs remain gated on multi-geometry
QE cross-code calibration; VASP is not installed on the checked paths.
New result placement remains subject to Yile's repository decision; the HPC
scratch campaign is self-contained until then. See
[ROADMAP_AND_STATUS.md](ROADMAP_AND_STATUS.md) for the synthesized rationale
and next gates.
