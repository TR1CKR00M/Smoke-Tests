# Charged-defect MLIP: current status and executable roadmap

Updated 2026-11-21. This is a local review artifact for the current campaign.
It synthesizes the earlier literature memo, the newer roadmap, the pasted
discussion, repository history supplied by the user, code audit, and the first
Rockfish jobs. It does not publish results or choose a repository.

## Executive read

The useful question is not whether a model can produce a smooth curve as a
supercell grows. It is whether the charge-aware model gives reliable defect
energetics for an application that needs large, interacting, or thermally
sampled defect structures. Static formation energies and transition levels
can usually stay with small-cell DFT plus an anisotropic finite-size
correction. Therefore:

1. Keep the held-out, fixed-cell benchmark as the low-cost model gate.
2. Make charge-state transfer, defect-type transfer, and charge-localization
   auditing the near-term scientific core.
3. Use defect-pair energetics as the first physical diagnostic for a
   long-range model. Keep supercell-size transfer as a small, high-charge
   diagnostic figure.
4. Only then build an application chain: MLIP-derived binding/free-energy or
   migration parameters feed a defect thermodynamics or kinetic model. For
   fixed charge states, run separate trajectories and combine thermodynamically;
   current models do not dynamically exchange electrons with a reservoir.

## What has been learned

### Zero-cost scale gate (D0)

The actual V_Sb1 PBE cell is 12.0572 × 11.4465 × 12.0598 Å. Using the
published anisotropic *static* Sb2Se3 dielectric tensors and scanning all six
axis assignments gives a point-charge-plus-uniform-background screening
estimate:

| Charge | Wang et al. 2022 tensor | 2025 PE tensor |
|---:|---:|---:|
| −1 | 15.7–18.8 meV | 18.9–22.2 meV |
| −2 | 62.9–75.1 meV | 75.4–88.9 meV |
| −3 | 141.6–169.1 meV | 169.7–200.1 meV |

This is a *screen*, not a production correction: the POSCAR-to-literature axis
mapping is unverified, and final charged-defect corrections should use the
actual dielectric tensor and relaxed structures in an anisotropic
Kumagai–Oba workflow. q=−1 does not justify a broad size campaign; q=−2 is
borderline above 50 meV, and q=−3 clearly passes the scale gate. So retain a
small D3 diagnostic only for the high-charge cases with an application
motivation. Do not put expensive large-cell HSE relaxation on the critical
path.

### Method implementation and first Rockfish evidence

- `les_fit` at commit `a886785caa4182a0effb95d95f0e402881adfc4d` is a usable
  MACE-LES training extension (CC BY-NC 4.0). It does not provide an Sb/Se
  checkpoint or a charged Sb2Se3 example. The pinned MACE code accepts a
  graph-level categorical `total_charge` embedding with MACELES, so a
  from-scratch charge-conditioned fit is implementable. That embedding is a
  learned graph feature; it does not literally implement atomwise
  concatenation `B_i ⊕ Q`, and it does not constrain the sum of LES latent
  charges to the physical Q.
- Torch 2.5.1+cu124 on an L40S passed one-epoch raw-checkpoint training and
  finite energy/force evaluation for MACELES/Q. Its latent-charge output is
  accessible for auditing. The optional TorchScript side artifact fails on a
  heterogeneous `GenericJointEmbedding.specs` dictionary; Python/ASE raw-model
  use works.
- A MACE/Q one-epoch smoke passed and showed that changing Q changes the
  prediction. It reused one geometry, so it proves the input path only, not
  accuracy.
- The official MACE-POLAR-1-M checkpoint loaded in periodic mode and its
  predicted partial charges sum to the requested Q to numerical precision.
  On five charge-matched validation frames, force component RMSE was about
  1.37 eV/Å for q=−3 and 0.68–0.73 eV/Å for q=−2…+1. This is a zero-shot
  interface/OOD screen, not a trained benchmark. Its molecular OMol25,
  omegaB97M-V energy baseline is incompatible with the PBE pseudopotential
  absolute energy scale, so raw cross-functional energy differences are
  meaningless.
- MACELES' Ewald k=0 convention is suggestive of compatibility with a
  compensating-background DFT setup. It is not, by itself, proof that all
  periodic charged-cell energy terms, self-energies, and screening conventions
  match. The pLES preprint's charged-cell artifact analysis makes this an
  explicit validation requirement.

### Literature boundary

- The Walsh Sb2Se3 preprint is the charge-state/data baseline, but it uses one
  59-atom cell. Its reported Supplementary Information S5 comparison favoring
  a global charge embedding over MACE-LES/MACE-POLAR has not been independently
  checked against the SI tables, so treat it as a hypothesis to reproduce,
  not a settled result.
- The SrTiO3 long-range benchmark is a useful design template, but its
  published size-transfer examples are neutral defect systems; they do not
  establish performance for charged periodic Sb2Se3.
- No cited LES/POLAR publication demonstrates the specific charged,
  anisotropic Sb2Se3 setting here. The benchmark should test that transfer
  directly and audit charge localization and periodic electrostatics.

## Benchmark sequence and gates

### Gate A — held-out fixed-cell static benchmark (baseline and one-seed Polar runs complete)

Use the frozen 59-atom V_Sb1 PBE+D3 split: 2,261 train / 685 validation /
523 test frames, with complete distortion trajectories separated by split.
All five charge states are represented in every split. The actual train / valid
/ test counts for q = (−3, −2, −1, 0, +1) are respectively
(533, 399, 416, 504, 409) / (214, 85, 77, 178, 131) /
(79, 117, 86, 127, 114). All 3,469 frames carry a valid Polar `total_spin`
label (multiplicity 1 or 2), so per-charge validation offsets and test metrics
are defined for each state.
Compare the same held-out test frames for:

1. MACE with a categorical graph-level total-Q input, trained from scratch.
2. MACELES with the same total-Q input, trained from scratch.
3. MACE-POLAR-1-M fine-tuned on PBE energy/forces, carrying its required
   total-charge and total-spin information.

Report, per charge: raw energy MAE/RMSE, validation-offset-corrected energy
MAE/RMSE, energy-ranking Spearman correlation, force errors, and the regret
when selecting the lowest-energy candidate among the held-out single-point
frames. The validation offset is fitted on validation only. Compare all
models against the same test split; a held-out-frame minimum is not a
relaxed-ground-state search. Repeat promising models with independent seeds
before making a scientific ranking. Exclude MH-1 and the Walsh checkpoint from
publication claims until their exact head, source, training lineage, and
charge mapping are proven.

The seed42 MACE-Q/MACELES-Q baseline, paired `use_embedding_readout=true`
ablation, independent seed43 fits, and a second trajectory-disjoint split
have completed. The readout changes raw energy offsets but does not improve
the primary-split q=0/+1 rankings; it is a local implementation check, not a
faithful Walsh reproduction. More importantly, the primary split's q=0/+1
ranking failures do not reproduce on split 2: all four split-2 models rank
both charges strongly, with whole-test regrets no greater than 0.0003 eV.
This is substantial trajectory/split sensitivity, not evidence that either
architecture wins. See the [independent split audit](results/c1_split_audit/C1_INDEPENDENT_SPLIT_AUDIT.md).

The split-2 test still contains only two held-out trajectories per charge
from the same source pool; q=0 split-2 validation-offset energy MAE remains
0.16–0.27 eV despite good within-charge ranking. Gate A's baseline and one-seed Polar held-out runs are complete. Polar has
strong within-q ranking for q=−3/−2/−1, weak q=0 ranking (regret 0.253 eV),
and q=+1 regret 0.105 eV. This is one seed on one split. Charge-readout /
formation-energy conventions and a separately reproduced Walsh-like baseline
remain open.
No cross-charge, defect-type, or size-transfer claim follows from C1.

### Gate B — charge-state and defect transfer

The leave-one-charge-out design is frozen in
[`CHARGE_TRANSFER_PROTOCOL.md`](CHARGE_TRANSFER_PROTOCOL.md). Five folds were
prepared with train/validation from split 2 and tests from both disjoint C1
test splits: each fold removes one charge from train and validation and tests
only that q's four held-out paths. The four-path manifest and all generated fold-file hashes match locally and
on Rockfish. Expanding the held-out tests left every train/validation file
byte-identical to the folds used by the active fit array.
The C1 MACE/MACELES runs use categorical charge classes, so the transfer runs
switch to the pinned MACE code's supported continuous scalar `total_charge`
embedding and include the known categorical `total_spin` label. One-epoch
MACE preflight `33260426` completed with exit code 0, including unseen-q
inference and output writing; its one-epoch errors are not accuracy evidence.
The frozen 20-fit matrix (`33260438`) and four-path held-out evaluation
(`33260492`) completed with exit code 0 for all 40 tasks. Models, metrics, and
predictions are copied locally; all 60 SHA256 values match Rockfish. The earlier
two-path evaluation array `33260439` was cancelled before starting. Summary:
[charge-transfer results](results/c1_charge_transfer/summary/CHARGE_TRANSFER_RESULTS.md). No test-fitted energy offset will be used for a
charge absent from validation.

Defect-type transfer remains separately blocked: the workspace has V_Sb PBE+D3
but V_Se HSE06, no matched V_Se PBE set, and no approved new DFT expansion at
this stage. Split by whole defect/relaxation trajectory, never adjacent
frames. Do not infer formation energies by comparing raw energies across Q
without electron/chemical potentials and finite-size conventions.

### Gate C — charge-localization audit

For representative structures, compare Polar's charge response and LES
latent-charge response against a consistent DFT density-difference
partitioning, such as Bader charges or integrated real-space defect-neighborhood
charge. Existing OUTCAR-derived energy/force trajectories do not contain the
required charge-density grids, so this needs CHGCAR/AECCAR or a new density
calculation. A correct sum of atom charges only validates Polar's constraint;
it does not prove physically correct localization. LES latent charges are
response variables, not DFT partial charges.

### Gate D — defect-pair diagnostic and application path

Use a neutral opposite-charge defect pair (initial candidate: V_Se donor +
V_Sb acceptor, with charge states checked against transition levels) and
measure relative binding energy versus separation. Do not evaluate the current
C1 V_Sb-only checkpoints on that pair and call it a long-range comparison:
that would confound electrostatics with transfer to a new defect type. First
train each model family on isolated V_Se and V_Sb configurations at the same
DFT level and compatible charges, while keeping every pair configuration out
of training. Hold out distance ranges and crystallographic directions so the
pair test probes interaction transfer rather than interpolation over paired
geometries.

This tests defect interaction and screening more directly than making cell
size the paper's organizing theme. Choose charge states only after confirming
that both defects are thermodynamically relevant over a common Fermi-level
range. In a 120–240 atom cell, start with one crystallographic direction and
about 10–15 fixed-geometry PBE+D3 Gamma-point distances; add a second direction
only if the first is clean and the anisotropy is resolved. Define the curve
relative to a predeclared far-separation pair at the same composition/cell,
then compare DFT and model interaction curves, not raw absolute energies.
Use normalized RMSE over a predeclared held-out distance interval, divided by
the DFT curve's full interaction amplitude, plus the sign and ordering of
the anisotropic response. A zero or near-zero far-field value alone is not a
stable denominator for an error threshold. Add a few HSE points only after
PBE convergence and the level-of-theory audit. Compare with the analytic
anisotropic electrostatic envelope and account for periodic images. No pair
result is publishable until QE passes the multi-geometry cross-code gate.
The local data currently contain V_Sb PBE+D3 trajectories and V_Se HSE06
trajectories, but no same-level V_Se PBE set. That is an additional data gate:
find or generate matched isolated-defect labels before training the D2 models.

If the curve passes, use its binding/free-energy parameters in one concrete
coarse-scale model: defect thermodynamics or kinetic Monte Carlo/annealing.
The MLIP supplies atomistic energies, forces, barriers, and finite-temperature
free energies; a cluster expansion or lattice model turns these into
configuration probabilities and interactions, and thermodynamic solvers or
kMC evolve concentrations and populations over macroscopic times. Select one observable and one
experimental anchor before broadening scope. Grain-boundary segregation is a
later extension. Dynamic electron capture/emission requires a grand-canonical
or constant-potential model and is outside current fixed-Q MLIPs.

### Gate E — size diagnostic, then Sb2Te3 contrast

Only if a target application needs dilute defects or large cells, embed
matched relaxed V_Sb1 structures into 2×/4× cells and run a few dozen PBE
Gamma-point single points for q=0 and high-charge q=−2/−3. Show raw energies,
energy differences, and anisotropic Kumagai–Oba-corrected values separately.
This is a diagnostic panel, not the core paper. Use Sb2Te3 later as a strong
screening contrast and application test, after checking its band edge and
defect charge-state relevance.

## Current blockers and ownership

### Final Rockfish snapshot (2026-11-23 08:16 UTC)

- Seed-42 MACE-Q and MACELES-Q training and held-out evaluation completed with
  exit code 0. See [the preliminary C1 report](results/c1_seed42/PRELIMINARY_RESULTS.md).
  Both rank q=−3…−1 distortions well, but have negative energy ranking
  correlation at q=0 and +1; held-out single-frame selection regret is
  0.2515 eV at q=0 and 0.512–0.588 eV at q=+1. These are one-seed,
  fixed-cell results, not charge-state transfer or an overall model ranking.
- Readout ablation training (`33260100_[0-1]`) and held-out evaluation
  (`33260102_[0-1]`) completed with exit code 0. Models, predictions, and
  metrics are copied under [the readout results](results/c1_readout_seed42/);
  model and held-out output SHA256 values match Rockfish. The added channel
  shifts raw energy offsets, but does not resolve q=0/+1 ordering: test
  Spearman correlations remain negative and selection regrets equal the
  corresponding baseline models. Validation-offset energy MAE changes are
  mixed. This is evidence about the fixed-cell ablation, not yet a Walsh
  reproduction or a transition-level result.
- Independent seed 43 MACE-Q/MACELES-Q fits (`33260217_[0-1]`) and held-out
  evaluations (`33260218_[0-1]`) completed with exit code 0. Models, training
  outputs, held-out metrics, and predictions are copied under
  `results/c1_seed43/` with matching Rockfish/local hashes. On the primary
  split, the q=0/+1 failure repeats across seeds but is localized to held-out
  paths D_-40, D_-20, and D_-30; it is not a generalization conclusion.
- A second trajectory-disjoint split (`split_seed_20261122`) was trained and
  evaluated successfully. Training array `33260322_[0-3]` and held-out
  evaluation `33260323_[0-3]` all completed with exit code 0. The local hashes
  of all four models, held-out metrics, and prediction files match Rockfish.
  On split 2, q=0 has Spearman 0.989–0.998 and zero whole-test regret; q=+1
  has Spearman 0.925–0.957 and 0–0.0003 eV regret. The primary split's q=0/+1
  failures therefore do not reproduce. Each split still has only two test
  trajectories per charge; keep them separate and report the contrast as
  strong trajectory/split sensitivity. The complete per-charge and
  per-trajectory results are in
  [the split audit](results/c1_split_audit/C1_INDEPENDENT_SPLIT_AUDIT.md).
- The original seed-42 Polar job (`33260051_2`) timed out at four hours after
  epoch 73. Guarded continuation `33260098` remains running from checkpoint.
  The continuation has written the raw model (SHA256 `e46dbab0dee7d28d68bf7067c92bce4e8f01556f50e9d04a72f7f8a58ce82a4c`); its latest
  validation log reached epoch 98 (47.99 meV/atom energy RMSE, 0.08532 eV/Å
  force RMSE). Optional TorchScript compilation failed on an `o3.Irreps`
  annotation, but the raw model is available to `mace_polar`. Held-out
  evaluation `33260146_2` completed exit 0. The raw model, held-out metrics,
  predictions, and training outputs are archived in
  [the Polar result package](results/c1_polar_seed42/POLAR_C1_RESULTS.md); all
  key local/remote hashes match. Results are one-seed same-cell evidence. Direct wall-time
  extension was denied by cluster policy.
- QE 7.3.1 q=0 cross-code calibration `33260083` failed before its 32-task
  step launched (`srun` timed out waiting for task launch). It produced no QE
  reference result; do not mix QE labels into the VASP benchmark without
  multi-geometry force and relative-energy calibration. No retry has been
  submitted. Earlier broad dependency arrays were cancelled and replaced
  with narrower chains so Polar does not block other stages.

- No VASP executable/module was found on checked Rockfish locations, but QE
  7.3.1 CPU is installed. Official QE PSlibrary scalar-relativistic PBE PAW
  potentials for Sb and Se match the existing VASP valence counts (5/6), and a
  neutral q=0 cross-code single-point calibration job 33260083 failed before QE started (Slurm task-launch timeout); it produced no result.
  QE uses a distinct PAW dataset, so its raw total energy cannot be mixed into
  the VASP labels. Only after force and relative-energy calibration should QE
  be considered for D2/D3 points; the current held-out MLIP benchmark continues
  to use the existing VASP data only.
- Live GitHub state checked 2026-11-21: [Smoke-Tests PR #23](https://github.com/TR1CKR00M/Smoke-Tests/pull/23)
  is open and says it consolidates the work from [#20](https://github.com/TR1CKR00M/Smoke-Tests/pull/20),
  [#21](https://github.com/TR1CKR00M/Smoke-Tests/pull/21), and
  [#22](https://github.com/TR1CKR00M/Smoke-Tests/pull/22), which now display
  Closed. The agreed comment is visible on
  [Polar_bench_test PR #3](https://github.com/TR1CKR00M/Polar_bench_test/pull/3).
  PR #23 still leaves the canonical home for new results to Yile, with
  `Polar_bench_test` as its suggestion. Keep the campaign in private local
  review artifacts and the isolated Rockfish scratch directory until that
  decision.
- `source_lock.json` pins source archives, package versions, model SHA256s,
  split hashes, and job IDs. Continue registering each run and preserve raw
  logs, checkpoints, and outputs before interpreting results.

## Primary references

- King et al., LES: [Nature Communications 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12488997/)
- General LES augmentation and MACE implementation: [arXiv 2507.14302](https://arxiv.org/html/2507.14302v1)
- Training extension: [ChengUCB/les_fit](https://github.com/ChengUCB/les_fit) (CC BY-NC 4.0)
- Charged Sb2Se3 defect baseline/data source: [Wang, Mosquera-Lois & Walsh, arXiv 2603.05238](https://arxiv.org/html/2603.05238)
- Long-range defect benchmark design: [Wong et al., arXiv 2610.00794](https://arxiv.org/html/2610.00794v1)
- Periodic charged-cell LES caveat: [pLES, arXiv 2611.06575](https://arxiv.org/pdf/2611.06575)
- Polar method and release: [MACE-POLAR-1 paper](https://arxiv.org/html/2602.19411), [MACE electrostatics guide](https://mace-docs.readthedocs.io/en/latest/guide/polar_mace.html)
- Sb2Se3 dielectric tensor: [Wang et al. 2022](https://discovery.ucl.ac.uk/id/eprint/10147714/1/d1cp05373f1.pdf)
- Anisotropic finite-size correction: [Kumagai & Oba](https://arxiv.org/pdf/1402.1226)
