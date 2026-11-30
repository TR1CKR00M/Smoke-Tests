# Direct embedding-readout ablation (C1, seed 42)

## Scope

Two otherwise matched fixed-cell models add MACE's geometry-independent global-Q embedding readout to the C1 graph-Q models: MACE-Q and MACELES-Q. Both were trained from scratch on the same frozen trajectory-disjoint PBE+D3 V_Sb1 split. The held-out set has 523 frames from one 59-atom cell; it does not test charge-state, defect-type, or supercell-size transfer.

Training jobs `33260100_0` and `_1` and evaluation jobs `33260102_0` and `_1` completed with exit code 0. `metrics.json`, per-frame predictions, and model files are preserved in this directory. Remote and local SHA256 values match for both models, both metrics files, and both prediction CSVs.

## Result

The readout changes raw total-energy errors, but there is no consistent improvement after per-charge validation-offset calibration. More importantly, it does not repair the q=0 or +1 geometry ranking. Across all four baseline/readout models, q=0 selection regret is 0.2515 eV. At q=+1 it is 0.5120–0.5884 eV; both readout runs select the same wrong held-out candidate as their baseline architecture.

| Architecture | q | Raw energy MAE (eV) | Validation-offset MAE (eV) | Force RMSE (eV/Å) | Within-q Spearman | Held-out selection regret (eV) |
|---|---:|---:|---:|---:|---:|---:|
| MACE-Q | 0 | 0.5951 | 0.4617 | 0.0800 | −0.112 | 0.2515 |
| MACE-Q + readout | 0 | 2.0195 | 0.4714 | 0.0827 | −0.110 | 0.2515 |
| MACE-Q | +1 | 2.4168 | 1.1261 | 0.1242 | −0.057 | 0.5884 |
| MACE-Q + readout | +1 | 1.7233 | 1.0824 | 0.1257 | −0.070 | 0.5884 |
| MACELES-Q | 0 | 0.9788 | 0.5164 | 0.0814 | −0.123 | 0.2515 |
| MACELES-Q + readout | 0 | 1.9387 | 0.5377 | 0.0826 | −0.146 | 0.2515 |
| MACELES-Q | +1 | 1.6861 | 1.1511 | 0.1221 | −0.137 | 0.5120 |
| MACELES-Q + readout | +1 | 4.3473 | 1.1391 | 0.1158 | −0.081 | 0.5120 |

## Interpretation and limits

A geometry-independent term can shift charge-state energy baselines, but cannot change forces or within-charge geometry ordering by itself. The observed ranking and regret results are consistent with that limitation. These values do not establish transition levels: charged-defect formation energies still require a common chemical-potential convention and finite-size treatment. The ablation is a local implementation check, not a faithful reproduction of Walsh et al.'s full model/data benchmark, and it is only one initialization seed.

See [the four-model comparison](../c1_combined/C1_COMPARISON.md) and the [campaign claim/evidence matrix](../../CLAIM_EVIDENCE_MATRIX.tsv).
