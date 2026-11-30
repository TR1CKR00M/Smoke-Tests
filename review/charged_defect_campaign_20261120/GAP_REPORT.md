# Evidence gap report

Updated 2026-11-21. This file distinguishes campaign observations from
publication-ready claims. See `CLAIM_EVIDENCE_MATRIX.tsv` for row-level
claim-to-artifact mapping.

## Verified within the current local campaign

- The C1 dataset is frozen, trajectory-disjoint, hashed locally and on
  Rockfish, and stratified so every charge state occurs in train, validation,
  and test. The test set is fixed-cell, one defect family, and does not test
  charge-state transfer.
- Seed42 MACE-Q and MACELES-Q training and held-out evaluation completed. Their
  exact model and prediction hashes are recorded in `source_lock.json`; test
  predictions retain source frame identity. The preliminary report states
  per-charge results and candidate-selection regret.
- `les_fit` supports a MACE-LES implementation and training examples, but the
  inspected repository does not provide an Sb/Se charged-defect model or a
  directly reusable checkpoint. The `les_fit` repository is CC BY-NC 4.0;
  current work is an independently staged fit, not redistribution of its
  published weights.
- The split-2 MACE-Q/MACELES-Q fits and held-out evaluations completed for
  seeds 42 and 43; final model, metric, and prediction hashes match Rockfish.
  On that disjoint held-out path set, q=0 and q=+1 ranking is strong for both
  families. This verifies execution and per-split metrics, not transfer beyond
  the fixed-cell V_Sb1 source pool.

## Partial or provisional

- D0 uses two published static dielectric tensors, the actual V_Sb1 cell
  lengths, point charge plus neutralizing-background Ewald, and all six axis
  permutations. It is a scale screen. The tensor for this exact VASP setup and
  unambiguous crystallographic axis mapping are absent; no production
  Kumagai-Oba correction has been run.
- The primary split's q=0/+1 failures repeat across seeds, but the independent
  split reverses them: split-2 q=0 Spearman is 0.989–0.998 with zero whole-test
  regret; q=+1 Spearman is 0.925–0.957 with at most 0.0003 eV whole-test
  regret. The contrast shows strong trajectory/split sensitivity. Each split
  holds out only two paths per charge from the same source pool, and held-out
  minimum regret is restricted to single-point frames, not a relaxed
  ground-state search.
- The MACE-Q implementation conditions on a graph-level total-charge feature.
- The seed42 direct embedding-readout ablation and held-out evaluation now
  complete. It changes raw energy offsets but leaves q=0/+1 ranking negative
  and candidate-selection regret unchanged versus paired baselines. This is a
  tested implementation ablation, not a full replication of the Walsh
  architecture or its data/model protocol. Cross-charge formation energies
  and transition levels have not been computed.
- The direct readout is geometry independent: it can correct charge-state
  energy baselines but cannot change forces or rank structures within a fixed
  charge. Its scientific readout is therefore cross-charge energy differences
  or transition levels, with electron chemical potential and finite-size
  conventions made explicit. It should not be judged by the current within-q
  ranking failure alone.
- Polar's initial four-hour fit timed out at epoch 73; guarded recovery later
  completed and held-out job `33260146_2` exited 0. The one-seed result has
  strong q=−3/−2/−1 rankings, weak q=0 ranking (regret 0.253 eV), and q=+1
  regret 0.105 eV. Its charge sum matches Q within 8×10⁻⁷ e, which checks the
  constraint but not physical localization. See
  `results/c1_polar_seed42/POLAR_C1_RESULTS.md`.
- LES omitting reciprocal k=0 is suggestive for charged periodic calculations,
  but not sufficient evidence that its latent electrostatic energy has the
  same self/background/screening convention as the VASP PBE+D3 target.
- PBE pseudopotentials and QE are staged, but the neutral cross-code
  single-point `33260083` failed before task launch. No QE result exists; new QE
  labels should remain outside the
  VASP training target until multi-geometry and force/relative-energy
  comparison supports compatibility.
- Walsh SI S5 is only a reported comparison from the main text; the SI values
  and exact dataset/model protocol have not been independently checked here.

## Missing gates

- Continuous-Q MACE-Q/MACELES-Q leave-one-charge-out benchmark. Five folds
  and a matched local/Rockfish data manifest are prepared; preflight `33260426`
  passed, and the 20-fit training/evaluation arrays `33260438/33260439` are
  submitted.
- Independent-seed Polar replication, only if warranted by the single-seed
  results; physical charge localization remains separately blocked on DFT
  charge-density data.
- Source-faithful comparison of the direct-Q readout implementation with the
  Walsh architecture, plus a thermodynamically well-defined cross-charge
  energy/transition-level evaluation.
- QE versus VASP force and relative-energy calibration on multiple geometries
  and charge states.
- D2 physically checked neutral defect-pair binding curve; this is the next
  recommended long-range physical diagnostic after theory and cross-code gates.
  The current C1 V_Sb-only models cannot be used for this pair claim; first fit
  on isolated V_Se and V_Sb data, then hold all paired geometries out. In the
  current workspace V_Sb trajectories are PBE+D3 while available V_Se
  trajectories are HSE06; no same-level V_Se PBE trajectory set was found.
  Do not mix those labels as a single-fidelity training set.
- D3 small high-charge cell-size diagnostic, if the eventual application
  needs dilute defects or larger cells.
- C2 DFT charge-density references for physical charge-localization auditing.
- One application observable, atomistic-to-coarse-grained handoff, and
  experimental anchor.
- Yile's canonical repository choice. Until then, keep results local and in
  isolated Rockfish scratch; do not publish to either candidate repository.

## Current recommendation

The fixed-cell MACE-Q/MACELES-Q baseline has two seeds on the primary split
and two seeds on an independent split; q=0/+1 outcomes change strongly with
the held-out paths. The seed42 readout result remains a bounded
implementation ablation. Finish Polar held-out evaluation before comparing
families. The C1 categorical-Q models cannot by themselves test transfer to
an unseen class, so a continuous-Q plus spin-conditioned leave-one-charge-out
benchmark is prepared from existing labels and a one-epoch preflight is
submitted. Then calibrate QE against VASP on multiple matched geometries and
forces before considering new DFT labels. Keep D2, D3, and charge-density
calculations behind their data and electrostatics gates; size transfer remains
secondary. Build a coarse-grained thermodynamic or kinetic model only after
the MLIP supplies validated binding, migration, or finite-temperature
free-energy parameters and one experimental observable has been selected.
