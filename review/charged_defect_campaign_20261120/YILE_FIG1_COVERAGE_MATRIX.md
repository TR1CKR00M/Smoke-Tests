# Yile Figure 1 coverage audit and comparison package

## Scope

The supplied Figure 1 is a five-charge-state V$_{Sb(1)}$ bond-distortion PES/relaxation comparison. Its profile panels show relative energy and structural accuracy across charge states; it is distinct from C1/C2 fixed-cell single-point energy/force evaluation.

The original upstream results CSVs are now included locally from [`TR1CKR00M/Polar_bench_test`](https://github.com/TR1CKR00M/Polar_bench_test/tree/main/results/full), pinned at commit `fe3ca5115e28c34ae2a380be7f7830547bf6adb9`. They contain 469 rows: seven series (DFT plus six MLIPs) over 67 starts each. The 65 common `D_-60..D_60` starts are supplemented by q=−3 `Unperturbed` and `Rattled`. In the upstream profiles, `Unperturbed` is plotted at x=0 alongside the explicit 0% point; `Rattled` is excluded from the distortion axis. Both remain in the source ground-state/energy-zero analysis.

## Rockfish follow-up, 2026-11-25

The campaign `yile_fig1_relax_20261125_r01` ran 29 model/checkpoint entries over the applicable charge scopes and collected 871 rows, including the two extra q=−3 starts. There were 809 converged relaxations, 62 BFGS failures, and 803 valid same-distortion DFT RMSD pairs. Failures are retained in the matrices. All four q=+1 continuous-Q LOCO checkpoints failed on every q=+1 start within the predeclared 200-step cap; this is an attempted-but-unconverged result.

The point-level Figure 1 data are now joined in [`YILE_FIG1_COMPLETE_POINT_MATRIX.csv`](yile_fig1_relax_20261125_r01/tables/YILE_FIG1_COMPLETE_POINT_MATRIX.csv): 469 upstream Yile records plus all 871 Rockfish attempts (1,340 unique source × model × charge × distortion rows). [`YILE_FIG1_COMPLETE_POINT_COVERAGE.tsv`](yile_fig1_relax_20261125_r01/tables/YILE_FIG1_COMPLETE_POINT_COVERAGE.tsv) records the outcome of every expected point; there are no absent roster records, while the 62 unconverged relaxations remain flagged and are not counted as successful curves. The merged render is [`PNG`](figures/yile_fig1_complete_all_models.png), [`editable PDF`](figures/yile_fig1_complete_all_models.pdf), and [`editable SVG`](figures/yile_fig1_complete_all_models.svg); its 3 × 5 profile grid separates published Yile models, foundation/POLAR reruns, and MACE/MACELES charge-aware models across all five charge states.

The three available shared baselines reproduce the old profile CSV closely on the 65 common distortion points: mean absolute relative-energy deltas are 3.0 meV (MACE-MH-1), 12.7 meV (MACE-MPA-0-Medium), and 4.0 meV (MACE-OMAT-0-Medium). Their q-resolved ground-state RMSD differences and energy minima are tabulated separately; MPA/OMAT energy differences can reorder near-degenerate minima, so do not infer exact ground-state identity from the mean profile agreement alone.

The fresh-run roster does **not** contain Yile's original MACE-POLAR FT, FT Stage2, or pbc weights. Their original 67-case results are retained as a distinct `Yile` source group in panel a. The current local C1 Polar fine-tune is a different checkpoint and overlaps its training/validation data. C1 categorical models also overlap train/validation labels; C2 LOCO models hold out the evaluated charge but the 13/15-start relaxation sweep extends beyond the frozen four-path test subset. Spin multiplicities follow the dataset q→(1,2,1,2,1) convention and are not independently derived from each OUTCAR.

## Task coverage

The complete charge-resolved coverage matrix is [`YILE_FIG1_FULL_COVERAGE.tsv`](YILE_FIG1_FULL_COVERAGE.tsv) (455 model × charge × task rows); the regenerated heatmap is in [`figures/yile_fig1_coverage.png`](figures/yile_fig1_coverage.png). “Complete” means the named task was evaluated over its declared data scope. “Partial” retains missing DFT pairs, unconverged starts, or incomplete training/test scope. It does not imply scientific validation outside that scope.

| Evidence group | Five-q PES | Force / static evaluation | Relaxation + RMSD | Unseen-q | Density localization | MD |
|---|---|---|---|---|---|---|
| DFT PBE+D3 | Partial¹ | Reference | Partial¹ | — | — | — |
| Yile original POLAR FT / FT Stage2 / pbc results | Complete² | — | Complete² | — | — | — |
| Rockfish MACE-MH-1 / MPA-0 / OMAT-0 | Partial³ | MPA/OMAT fixed-cell missing | Partial³ | — | — | — |
| Rockfish POLAR zero-shot / local C1 fine-tune | Partial³ | Available fixed-cell results | Partial³ | — | Missing⁴ | — |
| C1 MACE-Q / MACELES-Q categorical | Partial³ | Complete for C1 declared test split | Partial³ | — | Missing⁴ | — |
| C2 MACE-Q / MACELES-Q continuous-Q LOCO | Partial³ | Complete for C2 declared test split | Partial³ | Complete for C2 declared test split | Missing⁴ | — |

1. q=+1, D_-60 lacks a converged DFT reference; exclude it from paired same-distortion RMSD. 2. Imported upstream CSVs cover all 67 starts and report their model/DFT ground-state RMSDs; original Polar weights are not present in the Rockfish rerun. 3. The current run contains isolated relaxation failures; all 871 attempt rows are retained. Its MACE head is `omat_pbe` without D3 against PBE+D3 references. 4. Polar charge sums and LES latent variables are not density-grid/Bader/local-neighborhood validation.

## Figure and data artifacts

The C2 summary uses two model-family colors. Plot Atlas resolves a series palette from nested `roles` / `categorical` entries and otherwise falls back to neutral `#555555`; the C2 renderer now supplies both mappings explicitly and the PNG/PDF/SVG have been regenerated in blue/red. This figure is a fixed-cell C2 diagnostic, not a substitute for Figure 1 distortion-profile coverage.

- **Figure 1a ground-state RMSD comparison**, with Yile's original CSV results beside Rockfish reruns: [`PNG`](yile_fig1_relax_20261125_r01/figures/yile_fig1a_ground_state_rmsd.png), [`editable PDF`](yile_fig1_relax_20261125_r01/figures/yile_fig1a_ground_state_rmsd.pdf), [`editable SVG`](yile_fig1_relax_20261125_r01/figures/yile_fig1a_ground_state_rmsd.svg).
- **Yile's published Figure 1b–f profiles**, re-rendered from its upstream point CSV: [`PNG`](yile_fig1_relax_20261125_r01/figures/yile_fig1_published_profiles.png), [`editable PDF`](yile_fig1_relax_20261125_r01/figures/yile_fig1_published_profiles.pdf), [`editable SVG`](yile_fig1_relax_20261125_r01/figures/yile_fig1_published_profiles.svg).
- **Figure 1b–f available baseline/Polar five-charge profiles**: [`PNG`](yile_fig1_relax_20261125_r01/figures/yile_fig1_full_baseline_profiles.png), [`editable PDF`](yile_fig1_relax_20261125_r01/figures/yile_fig1_full_baseline_profiles.pdf), [`editable SVG`](yile_fig1_relax_20261125_r01/figures/yile_fig1_full_baseline_profiles.svg).
- **Figure 1b–f MACE-Q/MACELES-Q profile comparison**: [`PNG`](yile_fig1_relax_20261125_r01/figures/yile_fig1_mace_les_charge_profiles.png), [`editable PDF`](yile_fig1_relax_20261125_r01/figures/yile_fig1_mace_les_charge_profiles.pdf), [`editable SVG`](yile_fig1_relax_20261125_r01/figures/yile_fig1_mace_les_charge_profiles.svg).
- **Same-distortion paired RMSD coverage** (separate diagnostic from global-ground-state RMSD): [`PNG`](yile_fig1_relax_20261125_r01/figures/yile_fig1_rmsd_success_matrix.png), [`editable PDF`](yile_fig1_relax_20261125_r01/figures/yile_fig1_rmsd_success_matrix.pdf), [`editable SVG`](yile_fig1_relax_20261125_r01/figures/yile_fig1_rmsd_success_matrix.svg).
- Pointwise results, per-charge profiles, global-ground-state RMSDs, rerun agreement, captured Slurm logs, preflight receipt, and full checksums are under [`yile_fig1_relax_20261125_r01/`](yile_fig1_relax_20261125_r01/README.md).

## Remaining boundaries

The available data now cover every Figure 1 charge/distortion task for the declared Rockfish roster and retain Yile's original curves for comparison. Exact model-for-model reproduction of Yile's three original Polar variants still needs their original checkpoint files. The profile plots show within-model relative energies; MACE-POLAR's released atomic energy reference differs from the VASP PBE pseudopotential zero, so absolute totals must not be compared across those methods. The broader matrix still has missing density-localization and finite-temperature MD evidence, and it does not establish a universal LES-versus-POLAR ranking.

Other prior artifacts remain available: [`C2 fixed-cell charge-transfer summary`](figures/c2_charge_transfer_summary.png), [`C1 fixed-cell benchmark`](figures/c1_static_benchmark.png), and [`same-seed C1 three-model comparison`](figures/c1_three_model_primary_seed42.png).
