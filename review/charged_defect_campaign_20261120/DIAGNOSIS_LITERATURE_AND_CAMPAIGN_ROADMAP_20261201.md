# Charged MLIP diagnosis: literature and campaign roadmap

Updated 2026-12-01. This is an additive review of the ER extension, the current C1 evidence, and the next validation campaign. It does not revise or replace earlier campaign records. All proposed calculations belong under the dedicated Skipjack root `/weka/scratch/jhu/pclancy3/yi/charged_mlip/`; model-family comparison tables and figures remain in the Git review package, while large DFT outputs and checkpoints stay on cluster storage with manifests and hashes.

## 1. Scope and current evidence

The ER extension is a frozen, same-charge, trajectory-held-out benchmark for one 59-atom `V_Sb(1)` defect cell in **Sb₂Se₃**, using PBE+D3 labels from Wang et al.'s Zenodo dataset. It is not an Sb₂Te₃ result. The Sb₂Te₃ materials assets under `/home/jhu/ycao73/scratch_pclancy3/yi/Cr-Sb2Te3/` are a separate future transfer/application branch; they must not be pooled with these labels or used to claim validation of the current checkpoints. See the frozen [split manifest](data/split_seed_20261120/split_manifest.json) and the [ER comparison report](erstream_extension_20261130_r01/COMPARATIVE_ANALYSIS.md).

The current comparison has four model families and two seeds per family. The evidence supports these bounded conclusions:

- Force accuracy, same-charge energy ordering, and relaxed-minimum selection are different objectives. OMAT→MACE-ER fine-tuning reduces force RMSE relative to OMAT zero-shot, while energy MAE and held-out regret do not improve. DPA4C-ER converges the relaxation grid but has weak DFT-minimum selection. No family is a general winner.
- MACE-ER-T2 has better average held-out regret than T1, but worse relaxation regret. Both T2 seeds diverge to large negative predicted energies from `q=+1, D_-60`. This is a reproducible model-stability failure; the corresponding VASP relaxation reference did not converge, so there is no accepted same-distortion reference energy for that row.
- Per-charge metrics and path-level residuals show that the aggregate mean hides q=0 and q=+1 issues. Each held-out charge has only two independent distortion trajectories; frames within a trajectory are correlated. Report path-level uncertainty and avoid frame-bootstrap confidence intervals.
- T1 and DPA4C-ER produce finite response tensors that pass charge-sum and acoustic-sum numerical checks on five structures per seed. There are no C1 DFPT/Born or dielectric labels, so this is implementation consistency, not physical response accuracy. T2 and OMAT-FT response support is limited by the pinned response engine/cell constraints.
- The current relaxation grid overlaps train/validation structures and is diagnostic, not a blind relaxed-structure test. Validation-only, charge-specific energy offsets support within-charge comparisons; they remove cross-charge calibration and cannot be used as formation energies or charge-transition levels.
- Existing continuous-Q LOCO runs for older MACE-Q/MACELES-Q have completed, but `GAP_REPORT.md` and one claim-matrix row still show `RUNNING`. Their q=+1 results are severe extrapolation failures, but charge and spin are coupled in this dataset. Treat this as an older-model warning, not proof of the cause of the ER failure. Reconcile the stale status additively before publication.

The current story should be framed as **a diagnosis of what a charge-aware long-range architecture does and does not solve on a difficult defect landscape**, not as proof that adding PME/Ewald improves accuracy. ERStream is a memory-bounded execution engine. MACE-ER and DPA4C-ER are potential families; they are not author checkpoints, and these C1 runs are retraining/adaptation rather than reproductions of the paper's water/protein calculations.

## 2. Literature map and how it bears on this result

| Literature | Evidence useful here | Boundary for our interpretation |
|---|---|---|
| Wang, Mosquera-Lois & Walsh, [“Multifidelity Machine Learning Interatomic Potentials for Charged Point Defects,” PRX Energy 5, 043001 (2026)](https://doi.org/10.1103/tzwd-cl3y); [SI](https://journals.aps.org/prxenergy/supplemental/10.1103/tzwd-cl3y/SI.pdf); [data](https://doi.org/10.5281/zenodo.22756145) | Direct material/defect benchmark for Sb₂Se₃ `V_Sb(1)`. Its PBE reference landscape places the q=+1 negative-distortion branch at low energy; the foundation-model tests show that bulk pretraining alone does not guarantee defect-minimum recovery. It is the strongest external baseline for interpreting why `q=+1, D_-60` deserves a targeted replay. | The paper's global-charge-embedding and explicit electrostatics ablations (QET, MACE-POLAR, MACE-LES) are on `V_Se(1)`, a separate vacancy. Do not transfer those model rankings to our `V_Sb(1)` comparison. Its q=+1 DFT landscape is a diagnostic reference, not a matched MACE-ER prediction. The paper's separate PBE/HSE multifidelity claims and corrected formation energies do not turn our offset-corrected C1 errors into formation-energy accuracy. |
| Keeble et al., [“Detection and identification of vacancy defects in antimony selenide,” Nature Communications 17, 1413 (2026)](https://doi.org/10.1038/s41467-025-68153-x) | Positron-annihilation lifetime spectroscopy plus DFT provides an experimental anchor for vacancy populations: evidence supports Sb monovacancies in q=−3 and Se monovacancies in q=−2; vacancy signals differ across intrinsic, n-type, and p-type samples. This helps prioritize physically relevant charge states and eventual computed observables. | It does not validate the q=+1 C1 energy surface or the predicted atomic charges/Born tensors. Defect identity and charge-state assignments still rely on model/DFT interpretation. |
| Wang et al., [“Four-electron negative-U vacancy defects in antimony selenide,” PRB 108, 134102 (2023)](https://doi.org/10.1103/PhysRevB.108.134102) | First-principles global searches identify large charge-dependent reconstructions and negative-U behavior for Sb and Se vacancies. This motivates basin-aware PES scans and charge-specific geometry searches rather than treating charge as a small energy offset. | It is theory, not direct validation of the ER charge model; its functional, correction, and search protocol must be matched before comparing numerical transition levels. |
| Mosquera-Lois et al., [“Identifying the ground state structures of point defects in solids,” npj Computational Materials 9, 25 (2023)](https://doi.org/10.1038/s41524-023-00973-1); [structures](https://doi.org/10.5281/zenodo.6558244) | ShakeNBreak-style targeted bond distortions, all-atom rattles, and DFT confirmation expose hidden defect minima, including Sb₂Se₃ cases. This supports keeping the distortion branch, not only random thermal MD, as an acquisition axis. | Its recommendation is a structure-search protocol; it does not certify our fixed 67-start relaxation grid as held out. |
| Kim et al., [“Machine learning of charges and long-range interactions from energies and forces,” Nature Communications (2025)](https://doi.org/10.1038/s41467-025-63852-x); [LES augmentation framework](https://doi.org/10.1038/s41524-025-01577-7) | Latent Ewald Summation (LES) learns latent charges from energies/forces and couples them through a periodic long-range term; published work shows useful energy/force and response behavior across molecular, liquid, interface, and solid examples. It is an important architectural comparator. | LES latent charges are energy/force response variables, not automatically Bader charges. Local latent-charge models may miss truly nonlocal charge transfer, and good energy/force fits do not establish Born accuracy. The published suite is not a matched `V_Sb(1)` test. |
| [“Machine learning interatomic potential can infer electrical response,” npj Computational Materials (2025)](https://doi.org/10.1038/s41524-025-01911-z) | Demonstrates extracting polarization/Born effective-charge response from an LES potential trained on energies and forces. It provides a strong methodological comparator for the response branch. | It does not supply a DFPT reference for our C1 structures. Our model tensors still need same-geometry, same-functional response labels before any accuracy claim. |
| [“Long-Range Machine Learning Interatomic Potentials for Defect Energetics in SrTiO₃” (2026 preprint)](https://arxiv.org/abs/2610.00794) | A recent cross-architecture study compares MACE-POLAR, MACE-LES, LOREM, and short-range MACE on synthetic electrostatic tests and SrTiO₃ defect data. It is a useful protocol for separating the long-range mechanism from the backbone and testing defect energetics. | SrTiO₃ is an adjacent ionic oxide, not an Sb₂Se₃ chalcogenide. Its model ranking does not establish a winner for anisotropic charged `V_Sb(1)` defects. |
| [ERStream preprint](https://arxiv.org/abs/2611.37665), [MACE-ER](https://github.com/AM3GroupHub/mace-er), [DeepMD-LR](https://github.com/AM3GroupHub/deepmd-lr) | Establishes implementation/source context for projected learned charges, PME/Ewald, and memory-bounded evaluation. | Hardware scaling and protein/water results do not validate a 59-atom defect PES. No author checkpoints were available in the pinned source versions used here. |
| Freysoldt et al., [PRL 102, 016402 (2009)](https://doi.org/10.1103/PhysRevLett.102.016402); Kumagai & Oba, [PRB 89, 195205 (2014)](https://doi.org/10.1103/PhysRevB.89.195205) | Charged periodic supercells require image-charge/potential-alignment corrections; the Kumagai–Oba extension addresses anisotropic dielectric response using atomic-site potentials. This is essential for formation energies and charge-transition levels in anisotropic chalcogenides. | Current Makov–Payne numbers are screening estimates only. The dielectric tensor and axis mapping for the exact DFT setup are unresolved; they are not production corrections. |
| Kulichenko et al., [“Uncertainty-driven dynamics for active learning of interatomic potentials,” Nature Computational Science 3, 230–239 (2023)](https://doi.org/10.1038/s43588-023-00406-5); Jiang et al., [complex defect PES exploration (2024)](https://doi.org/10.1038/s41524-024-01207-8) | Supports committee-based exploration and the workflow “MLIP proposes candidates; DFT is the oracle.” Structure novelty and targeted PES search are useful complements to raw ensemble disagreement. | Acquisition must be evaluated against a frozen outer set at equal DFT cost. Lower uncertainty or a smoother trajectory is not evidence that the selected labels improved scientific predictions. |
| Sb₂Te₃ context: Jiang et al., [PRL 108, 066809 (2012)](https://doi.org/10.1103/PhysRevLett.108.066809); Hashibon & Elsässer, [PRB 84, 144117 (2011)](https://doi.org/10.1103/PhysRevB.84.144117) | STM/STS and defect calculations motivate Sb vacancies/antisites and growth/substrate-dependent Fermi-level effects as a separate Sb₂Te₃ validation target. | Sb₂Te₃ has different stoichiometry, defect chemistry, screening, and assets; it is a transfer test, not part of the Sb₂Se₃ C1 denominator. |

## 3. Working causal model: hypotheses to test

The current data locate failure modes but do not identify a single cause. Keep these as competing hypotheses until the replay distinguishes them:

1. **Sparse structural branch coverage:** a narrow, reconstructed q=+1 negative-distortion basin is underrepresented, and T2 exits the training support during minimization.
2. **Charge-head / electrostatic instability:** projected atomic charges or the PME term become extreme along the q=+1 path, despite exact total-charge conservation.
3. **Energy–force inconsistency or implementation issue:** the deployed model/optimizer force is not the gradient of the deployed energy under the same PME, precision, boundary, and neighbor-list settings.
4. **Charge/spin conditioning mismatch:** spin multiplicity is tied to charge in the source data, while the ER input/descriptor settings do not represent spin equivalently. This is plausible but unproven.
5. **Reference uncertainty:** the original q=+1, D_-60 VASP relaxation did not meet the acceptance threshold; the failed label may obscure whether the MLIP is entering a valid but differently relaxed basin.
6. **Objective mismatch:** per-charge validation offsets remove constant cross-charge errors, while energy MAE, within-charge regret, forces, and relaxation selection reward different model behavior.

The same-charge train/test split is grouped by full distortion trajectory. At two held-out trajectories per charge, cross-trajectory uncertainty is weakly estimated. Fit residuals at q=0/D_50, q=+1/D_-20 and D_-30, and q=−1/D_10 and D_20 are reproducible path/charge signals, not yet physical explanations.

## 4. Executable campaign and gates

### Stage 0 — reconcile and freeze the evidence (no new DFT)

- Add a dated status correction for the completed C1 continuous-Q LOCO campaign; leave the original historical `GAP_REPORT.md` untouched and point to the newer result file.
- Recompute per-charge/per-path metrics for all ER seeds and baselines: force errors, validation-offset energy residuals, within-q Spearman, selection regret, tail quantiles, relaxation failure, and minimum interatomic distance. Resample whole trajectories for intervals; do not treat frames as independent.
- Join frame IDs to split paths and calculate nearest-training geometric distance/local descriptor novelty. Publish train/valid/test residuals side-by-side.
- Record actual architecture differences. T1/T2 are not a one-factor depth ablation: interaction depth, cutoff, PME settings, and charge-head settings vary. Do not attribute their difference to depth alone.
- Preserve the original 1,876-row matrix and use a new dated diagnostic output directory.

**Gate:** all rows resolve to exact model hashes, split frame IDs, and source prediction files; grouped bootstrap resamples paths; all failed/unsupported states stay explicit.

### Stage 1 — Skipjack DFT setup smoke and anomaly replay

The active remote root is `/weka/scratch/jhu/pclancy3/yi/charged_mlip/`. Keep all new run inputs, Slurm files, logs, manifests, and outputs under that directory. The shared filesystem has a 2 TB free-space reserve rule; the verified WekaFS snapshot had 5.5 TB free. VASP is not installed on Skipjack. The available route is the already-tested Madaline QE build, so new QE outputs remain **cross-code diagnostics** until calibrated against the VASP PBE+D3 target.

1. Smoke the exact QE executable/linked libraries, UPFs, MPI launcher, pseudopotential checksums, non-SCF parser, restart path, and Slurm resource request on a tiny system. Confirm electron count, spin treatment, functional, dispersion, cutoff, k-grid, and convergence markers before the defect input.
2. Reproduce the fixed `q=+1, D_-60` geometry as a QE single point, then (if the single point and resource check pass) a short ionic relaxation with conservative step/force limits. Preserve all ionic steps, energies, forces, charges/density outputs, and errors. Do not overwrite the original failed VASP reference.
3. In parallel with the cross-code check, request a matched VASP rerun on a VASP-capable cluster if the exact C1 reference cannot be recovered. Compare multiple geometries and charge states before combining labels: q-specific constant energy offsets, relative-energy RMSE/ranking, force RMSE, and structural basin must be assessed separately.
4. Check the predicted T2 relaxation trajectory for minimum distances, force norms, local predicted-charge range/sum, short-range and reciprocal electrostatic energy/force components, and optimizer step size. Evaluate finite-difference energy gradients at the initial and selected outlier geometries with fixed precision and PME settings.

**Gate:** a DFT task is accepted only with matched input identity, finite energy/forces, converged SCF, explicit ionic convergence when relaxing, finite/physical geometry checks, known pseudopotential hashes, and a complete run manifest. A QE smoke pass proves operability, not C1 accuracy. Do not mix QE training labels into VASP PBE+D3 without the multi-geometry cross-code gate.

### Stage 2 — focused PES and force audit

- Compare T1, T2, OMAT→ER, DPA4C-ER, short-range/control models, and the published PBE baseline on identical fixed geometries: q=+1 D_-60, neighboring negative distortions, a low-energy q=+1 basin, q=0 D_50, and q=−1 D_10/D_20.
- Plot DFT and MLIP energy and force along a frozen coordinate that preserves the same atoms/cell. Add local relaxation from each selected point only after the fixed-path comparison is stable.
- Confirm `F = -∂E/∂R` numerically for each model at a small, predeclared sample. If energy/force components are exposed, separate short-range and PME contributions. Keep projected-charge sum and local-charge distribution as different checks.

**Gate:** replay is deterministic; no finite/gradient mismatch; no unbounded negative branch on the diagnostic path; model basin ranking is compared against an accepted DFT reference. If DFT does not converge, retain the reference as unresolved and do not score energy regret at that point.

### Stage 3 — measure active-learning value at equal DFT budget

Freeze an outer set of unseen whole trajectories before acquisition. Compare four selection arms under the same cumulative DFT budget and candidate pool:

- random sampling;
- charge × distortion-path stratified sampling;
- committee disagreement (energy differences and force vectors from independently initialized members);
- hybrid acquisition combining committee disagreement, local-structure novelty, model instability/charge anomalies, and the chance that the candidate changes the predicted lowest-energy basin.

Use matched budgets (pilot 20, 50, and 100 single-point labels; adjust only after the Skipjack cost pilot) and at least three matched retraining seeds per arm. Prevent outer-test leakage and keep every selected geometry's trajectory ID. Evaluate learning curves on the untouched set: per-q force RMSE, energy residual and calibration, within-q regret, basin/structure recovery, relaxation failures, and cost per accepted DFT label. Use whole-path bootstrap. Include a simple “always query the known anomaly branch” arm so the diagnostic value of active learning is not confused with hand-selected repair.

**Gate:** active learning has value only if, at equal DFT cost, it improves held-out science metrics over random and stratified sampling, with uncertainty intervals that resample trajectories. Acquisition-score reduction alone is not success.

### Stage 4 — matched model ablations and transfer

- Retrain matched controls on identical C1 labels, splits, loss, and compute: local short-range model; global total-Q conditioning; projected learned atomic charges + PME/Ewald; DPA4C-ER as a separate backbone. Use at least three seeds for a screening comparison and five if claiming a ranking.
- Treat spin as a separate factor only when labels support it. Since the current dataset couples charge and spin, add physically justified same-q spin controls or explicitly leave the causal contribution unresolved.
- Make depth/cutoff/PME a factorial ablation: hold other factors fixed while varying one, then test interactions. Existing T1/T2 results do not isolate depth.
- For LOCO charge transfer, expand the trajectory pool and report each held-out q separately. Distinguish joint charge/spin extrapolation from a charge-only transfer. Add `V_Se(1)` only after matched PBE+D3 isolated-defect data exist; current `V_Se` HSE labels cannot be silently mixed with `V_Sb` PBE+D3.

**Gate:** comparisons use identical input hashes and held-out whole paths; all model configs/checkpoints are immutable; no family winner claim from overlapping relaxation starts or two-seed aggregate metrics.

### Stage 5 — validate long-range physics and experimental relevance

- For charge localization, compare an explicitly defined observable (DFT density difference or real-space integration around the defect). Do not equate latent/projected ML charges to Bader charges without a matched definition and labels.
- For response, compute a consistent DFPT dielectric/Born reference (start with pristine Sb₂Se₃ and a neutral defect where the method is well-defined). Only score MLIP tensors after same-geometry, same-functional parity and acoustic/charge-sum numerical checks pass.
- For electrostatics, train on isolated defects and hold out all neutral/charged defect-pair geometries. After verifying a thermodynamically allowed opposite-charge pair, compare the DFT and MLIP interaction-energy curves across distance and crystallographic direction, relative to a predeclared far-separated configuration in the same cell. This is the clearest direct test of the long-range term.
- For size transfer, add a small, pre-registered 2×/4× high-charge test only if the application requires dilute-defect extrapolation. Compute the actual dielectric response for the chosen DFT settings and use an anisotropic Kumagai–Oba/FNV correction; do not promote the current scalar/static screening estimate.
- For experimental connection, prioritize defect charge states supported by positron lifetimes and combine corrected formation energies/transition levels with one selected observable (PALS defect concentration/lifetime or a clearly assigned trap measurement). Treat DLTS/TAS trap assignments as corroborating constraints, not unique atomistic labels.
- Keep Sb₂Te₃ as a separate material branch. First inventory the existing assets, identify their DFT settings, defect identities, and experimental context, then freeze its own train/test split and benchmarks.

**Gate:** physical claims require matched DFT inputs, converged corrections and uncertainty, independent held-out structures, and a linked experimental observable. A finite tensor or correct total-charge sum is not this gate.

## 5. Narrative for the paper and roadmap

A defensible paper story is:

1. **Problem:** short-range and foundation MLIPs often miss charge-dependent defect reconstruction; explicit long-range architectures introduce useful physics but their value is target-dependent.
2. **Benchmark:** freeze a trajectory-disjoint Sb₂Se₃ `V_Sb(1)` PBE+D3 dataset and compare architecture families without conflating execution engine, backbone, or charge mechanism.
3. **Finding:** architecture performance depends on the metric and charge/path: held-out energy/force errors do not guarantee stable relaxation or correct basin selection; OMAT force transfer is mixed; T2 has a reproducible q=+1 instability; response-engine checks do not establish physical Born accuracy.
4. **Diagnosis:** use targeted PES replay, gradient checks, per-path residuals, and matched DFT to distinguish data coverage, charge response, optimization, spin, and implementation hypotheses.
5. **Method contribution:** compare active-learning selection policies at equal DFT budget against a frozen outer test, then show whether targeted labels fix the failure and improve broader q/path metrics.
6. **Physical validation:** only after matched-level defect-pair/size and response tests pass, connect the model to an experimentally anchored defect observable. Sb₂Te₃ is a separate transfer chapter, not a merged C1 result.

Potential figure sequence: (1) current full family comparison; (2) charge × path residual maps and the q=+1 PES/relaxation replay; (3) acquisition learning curves at equal DFT budgets; (4) defect-pair interaction and/or DFPT response; (5) corrected thermodynamic/experimental comparison. Do not allocate a main-text figure to supercell scaling until the size gate shows it matters for the chosen application.

## 6. Immediate execution order

1. Skipjack QE smoke and the bounded five-step D_-60 pilot are complete. The run is reproducible and all SCF steps converged, but the final ionic force is above threshold and the result remains cross-code diagnostic evidence. Use it to scope a matched VASP rerun or multi-geometry QE–VASP calibration; do not add it to training or held-out labels.
2. Complete the no-new-DFT path-level residual/uncertainty report and reconcile the stale LOCO status row in a new dated registry/addendum.
3. Use pilot results to decide whether the next oracle should be a matched VASP D_-60 rerun, a QE–VASP calibration set, or both.
4. Only after that gate passes, launch the equal-budget active-learning experiment and matched ablation matrix.
5. Continue to defect-pair, Born/dielectric, size-transfer, and experiment only when their prerequisites above pass.

## 7. Skipjack smoke and pilot outcome (2026-12-01)

The dedicated directory was created with mode `0700` at `/weka/scratch/jhu/pclancy3/yi/charged_mlip/`. The actual shared WekaFS mount had 5.5 TB free against the 2 TB reserve rule. The ten pre-existing account jobs observed at setup were not modified. Relevant read-only material instructions and assets are under `/home/jhu/ycao73/scratch_pclancy3/yi/Cr-Sb2Te3/`; this is a separate Sb₂Te₃ asset branch. The DFT pilot itself uses the current Sb₂Se₃ C1 `V_Sb(1)` geometry, not Sb₂Te₃.

Skipjack has no VASP installation. Madaline's native QE 7.3.1 binary works with GCC 12.3, OpenMPI 5.0.10, and OpenBLAS 0.3.28. The working one-node launch recipe required 8 CPUs, `ulimit -l unlimited`, `SRUN_CPUS_PER_TASK=2`, and OpenMPI 5 `ob1` over `self,sm,tcp`; this avoids the UCX memlock failure. The MPI/memlock pattern was adapted from Madaline's successful GPAW Skipjack launch files; no custom Madaline QE launcher was found. The earlier failed launches (bad module-init path, Slurm CPU-variable mismatch, and UCX/RDMA memlock error) remain in separate scripts/logs. The 5.85 GB r04 raw output is preserved with SHA256 `1e540bf81a7f93e670acf1711c512026cc8c1ffc28b95f0c1662d9d2f3347a10`.

### Fixed-geometry SCF smoke

QE job `2408247` completed the PWSCF step with exit code 0. It evaluated the exact 59-atom `q=+1, D_-60` input, with 330 electrons, Gamma-only PBE+D3, spin enabled, 60/480 Ry wavefunction/density cutoffs, and the copied `Sb.pbe-n-kjpaw_psl.1.0.0.UPF` and `Se.pbe-n-kjpaw_psl.1.0.0.UPF`. The SCF converged in 21 iterations and returned finite total energy `−14807.69382605 Ry`; the corrected parser validated all 59 finite force vectors. The input SHA256 is `5a083324d28c8a1e0b7a4c9dba463f880266abb3b424fdaa21c1cad30d3a5423`; the QE executable SHA256 is `e32d1bd0e6c797738fb2b9ace9db8b353541e641d90eb06dd925a64c780cef80`.

The initial geometry is deliberately extreme: five Se–Se pairs are shorter than 2.0 Å, the nearest is 1.538 Å, and the maximum per-atom force is 130.77 eV/Å. QE used a different code and UPF pseudopotentials, a Gamma-only grid, and 60/480 Ry cutoffs; the frozen reference is VASP PBE+D3. Therefore this is a valid code-operability/fixed-geometry cross-code smoke only, not a matched energy comparison, a corrected C1 label, or physical validation.

### Five-step relaxation pilot

The corrected fixed-cell BFGS job `2408515` used the same 8-CPU/24-GB/30-minute cap. Three ionic steps completed before Slurm stopped the fourth SCF at the hard time limit (`TIMEOUT`, 00:30:06). The completed energies and QE aggregate total forces were:

| Ionic step | Energy (Ry) | Total force (Ry/Bohr) |
|---:|---:|---:|
| 1 | −14807.69382605 | 8.752865 |
| 2 | −14811.87801673 | 2.368506 |
| 3 | −14812.88547923 | 1.393502 |

The force and energy trend shows that the first local steps move downhill under this QE setup. The fourth-step energy `−14813.55130692 Ry` is an unconverged SCF snapshot and must not be included. The run did not meet the 0.01 eV/Å ionic convergence threshold and is not a completed relaxation or a VASP comparison. No training labels or frozen manifests were changed. All 13 files listed in `/weka/scratch/jhu/pclancy3/yi/charged_mlip/reports/SHA256SUMS_q1_Dm60_relax5_r03.txt` passed; the full machine-side record is `/weka/scratch/jhu/pclancy3/yi/charged_mlip/reports/q1_Dm60_relax5_r03_run_manifest.json`.

**Interpretation:** the Skipjack DFT executable, UPFs, scheduler allocation, MPI transport, fixed-geometry SCF, force parser, and a bounded ionic step sequence have now been exercised. The pilot does not resolve whether the T2 runaway is a model charge/PME instability, a learned-force/energy inconsistency, or OOD minimization. The next science gate is a matched VASP rerun or a multi-geometry QE–VASP calibration; no QE data should enter the C1 training target before that gate passes.

### Extended five-step rerun (r04)

To distinguish the earlier wall-time stop from a reproducible trajectory, job `2409807` repeated the same five-step fixed-cell BFGS sequence from the original frozen input in the new directory `runs/q1_Dm60_relax5_r04/`, with a 120-minute cap. It finished normally in 39:09 (`Slurm COMPLETED`, QE `JOB DONE`, exit 0), using 8 CPUs and 24 GB. All five SCFs converged for 59 atoms, `q=+1` / 330 electrons; the validator found finite energies and forces. Energies and QE aggregate total forces (Ry, Ry/Bohr) were:

| Ionic step | SCF iterations | Energy (Ry) | Total force (Ry/Bohr) |
|---:|---:|---:|---:|
| 1 | 21 | −14807.69382605 | 8.752865 |
| 2 | 18 | −14811.87801673 | 2.368506 |
| 3 | 16 | −14812.88547923 | 1.393502 |
| 4 | 16 | −14813.55130697 | 0.684571 |
| 5 | 15 | −14813.87561317 | 0.343651 |

All five points reproduce r03's first three converged points; r04 resolves the previously partial fourth point and completes the requested fifth point. The final maximum atomic force is `4.618449 eV/Å`, above the `0.01 eV/Å` ionic threshold. This is a completed five-step diagnostic, not a relaxed minimum or accepted training/reference label. QE remains unmatched to the VASP reference in pseudopotentials and related settings, so the energy is not a cross-code accuracy score. No benchmark labels or manifests were changed.

Input SHA256: `19ab46e832d40e234ee32d14faf79539e9fc826792fc9202c164bacca000376a`; output SHA256: `2df083dbc82244bffd0164b3189665d64e61b94e0a4365b12948b163a9dc1c40`. The manifest is `/weka/scratch/jhu/pclancy3/yi/charged_mlip/reports/q1_Dm60_relax5_r04_run_manifest.json` (SHA256 `fad207e474c6161582e67303be5a8e94709395d2aeba3756e4ff980ef4e5af65`); `sha256sum -c` passed its 13-file inventory at `/weka/scratch/jhu/pclancy3/yi/charged_mlip/reports/SHA256SUMS_q1_Dm60_relax5_r04.txt` (inventory SHA256 `7fc224170a0dc1cc3e55fdec8169e23ea145b8a538cc56f49775abacd28cb23b`).
