# D2 protocol: neutral charged-defect-pair interaction

Status: designed, **not submitted**. This protocol is the first new physical
diagnostic after the currently running fixed-cell C1 benchmark and the QE/VASP
cross-code gate.

## Question

Can a charge-aware long-range MLIP predict the interaction curve of a neutral
pair of oppositely charged defects from isolated-defect training data, including
the direction-dependent screening of orthorhombic Sb2Se3?

The primary candidate is a V_Se donor plus a V_Sb acceptor. Do not select charge
states by formal oxidation state alone. First verify from the defect formation
and transition-level diagrams that the two states are both relevant in a common
Fermi-level interval. The initial q=+1/-1 and q=+2/-2 pairs are candidates,
not assumptions.

## Model comparison

| Model | Training data | Role |
|---|---|---|
| MACE with global total-Q embedding | Isolated V_Se and V_Sb trajectories, same functional and relevant charge states | Short-range/global-Q baseline |
| MACELES with global total-Q embedding | Same isolated-defect data and split | Latent Ewald model; audit latent charge response separately |
| Fine-tuned MACE-POLAR | Same isolated-defect data; preserve total charge and spin labels | Charge-constrained polarizable model |
| Direct-Q energy-readout variants | Include only if C1 held-out readout ablation is viable | Distinguish geometry-independent charge energies from the structure-dependent PES |

The current C1 checkpoints are V_Sb-only and are not eligible for a
V_Se+V_Sb pair comparison: that would confound long-range interactions with
defect-type extrapolation. Train on isolated-defect data for both species.
Keep the entire pair curve test-only and do not tune hyperparameters against
it. If a later model is trained on any pair data, hold out complete distance
ranges and crystallographic directions.

### Data readiness check

The local workspace currently has V_Sb1 PBE+D3 trajectories and V_Se1 HSE06
trajectories, but no matching V_Se1 PBE or V_Sb1 HSE06 trajectory set. Those
two levels of theory must not be mixed as ordinary single-fidelity labels.
Before D2 submission, either identify a same-functional V_Se PBE dataset or
generate matched isolated V_Se/V_Sb structures and labels on one validated
DFT code. The existing V_Se HSE data may support a separately declared
multi-fidelity design, but it is not a substitute for same-level isolated
training data.

## DFT and geometry protocol

1. Use one orthorhombic cell large enough for non-overlapping pair images
   (initial estimate: 120–240 atoms). Confirm minimum-image pair distances and
   all defect-image distances before generating input files.
2. Place independently relaxed isolated-defect local structures into a common
   host cell. Use one fixed-geometry protocol for the primary curve; do not mix
   relaxed and unrelaxed points. A later local-relaxation curve is a separate
   experiment.
3. Sample 10–15 separations along one crystallographic direction first. Add a
   second direction only if the first direction resolves a stable DFT signal
   and the predicted anisotropy is distinguishable from numerical noise.
4. Set total cell charge to zero for each opposite-charge pair. Record the
   chosen defect charges, total spin, structure hashes, pair vector, image
   distances, and atomic coordinates. Keep functional, dispersion, cutoffs,
   smearing, and k-point convention identical across distances.
5. Use PBE+D3 single points as the first reference. Run a small cutoff/k-point
   convergence subset and 2–3 HSE single points only after PBE convergence and
   the QE/VASP energy/force calibration gate. Keep HSE labels separate from
   PBE labels unless a declared multi-fidelity model is used.

Rockfish has no VASP executable on the checked paths. QE 7.3.1 with official
Sb/Se PSlibrary PAWs is available, so new pair points depend on a successful
multi-geometry QE-versus-existing-VASP calibration. A single q=0 geometry is
only a smoke test. If that calibration fails, the pair calculation must move
to a VASP-capable cluster or stop before training on mixed-code labels.

## Labels and split

Use a pair interaction curve referenced to a predeclared far-separation pair
in the same cell and composition:

`DeltaE_int(r) = E_pair(r) - E_pair(r_far)`.

This avoids using raw absolute energies across different charge or composition
states. It does not eliminate periodic-image effects; compare with an
anisotropic electrostatic reference and verify the far-pair plateau against
the largest practical cell. Every pair geometry is held out of isolated-defect
training. Include near, intermediate, and far separations in the diagnostic
curve, and evaluate at least two directions if the DFT signal permits. Do not
split adjacent distance frames randomly or use the pair curve for model
selection.

## Metrics and decision gate

- Primary: DFT-versus-MLIP RMSE of `DeltaE_int(r)` on held-out distances.
- Normalize that RMSE by the full DFT interaction-curve amplitude over the
  predeclared test interval. Do not normalize by a near-zero far-field point.
- Also report max absolute curve error, sign of the interaction, pair-distance
  ordering, and directional anisotropy. Report all model seeds separately.
- Gate G3 passes only if at least one long-range model reduces held-out curve
  error against global-Q MACE, reproduces the physically expected sign and
  directional trend, and its normalized RMSE is below 0.20. If the DFT curve
  amplitude is below the numerical uncertainty floor, stop: the pair does not
  distinguish long-range models in that configuration.

## Coarse-graining handoff

If G3 passes, tabulate pair interactions and short-range corrections as
inputs to a lattice model or cluster expansion. Use that model to calculate
defect-pair populations or binding equilibria versus temperature and chemical
potential; kMC can then evolve those populations over annealing times. Compare
one chosen observable to DLTS, annealing, or another available experiment.
Current fixed-total-charge MLIPs cannot capture electron capture or emission
during one trajectory. Treat each charge state separately and combine state
free energies thermodynamically until a grand-canonical/electrochemical model
is developed.
