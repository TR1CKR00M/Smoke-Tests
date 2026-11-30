# C1 held-out comparison

Generated from the listed per-run `metrics.json` files. All runs use
the same held-out split SHA256: `7a9070f1abe0506ebfa1a0dbc033cda8f8ccec246805ad3ef2a5af85654e6826`.
This comparison is fixed-cell and single-point; it does not measure
charge-state transfer, relaxed ground-state search, or size transfer.

| Run | Family | Seed | q | N | Raw E-MAE (eV) | Valid-offset E-MAE (eV) | Force RMSE (eV/Å) | Spearman | Selection regret (eV) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| c1_mace_q_readout_seed42 | mace | 42 | -3 | 79 | 2.1153 | 0.2019 | 0.0334 | 0.997 | 0.0000 |
| c1_mace_q_readout_seed42 | mace | 42 | -2 | 117 | 0.0581 | 0.0725 | 0.0185 | 0.993 | 0.0024 |
| c1_mace_q_readout_seed42 | mace | 42 | -1 | 86 | 0.2474 | 0.1042 | 0.0240 | 0.998 | 0.0000 |
| c1_mace_q_readout_seed42 | mace | 42 | +0 | 127 | 2.0195 | 0.4714 | 0.0827 | -0.110 | 0.2515 |
| c1_mace_q_readout_seed42 | mace | 42 | +1 | 114 | 1.7233 | 1.0824 | 0.1257 | -0.070 | 0.5884 |
| c1_maceles_q_readout_seed42 | mace | 42 | -3 | 79 | 4.0446 | 0.6288 | 0.0306 | 0.998 | 0.0000 |
| c1_maceles_q_readout_seed42 | mace | 42 | -2 | 117 | 0.2839 | 0.0732 | 0.0183 | 0.999 | 0.0005 |
| c1_maceles_q_readout_seed42 | mace | 42 | -1 | 86 | 0.4111 | 0.0843 | 0.0251 | 0.998 | 0.0000 |
| c1_maceles_q_readout_seed42 | mace | 42 | +0 | 127 | 1.9387 | 0.5377 | 0.0826 | -0.146 | 0.2515 |
| c1_maceles_q_readout_seed42 | mace | 42 | +1 | 114 | 4.3473 | 1.1391 | 0.1158 | -0.081 | 0.5884 |
| c1_mace_q_seed42 | mace | 42 | -3 | 79 | 0.2434 | 0.3308 | 0.0299 | 0.999 | 0.0000 |
| c1_mace_q_seed42 | mace | 42 | -2 | 117 | 0.4033 | 0.0903 | 0.0207 | 0.963 | 0.0037 |
| c1_mace_q_seed42 | mace | 42 | -1 | 86 | 0.0919 | 0.1192 | 0.0273 | 0.999 | 0.0000 |
| c1_mace_q_seed42 | mace | 42 | +0 | 127 | 0.5951 | 0.4617 | 0.0800 | -0.112 | 0.2515 |
| c1_mace_q_seed42 | mace | 42 | +1 | 114 | 2.4168 | 1.1261 | 0.1242 | -0.057 | 0.5884 |
| c1_maceles_q_seed42 | mace | 42 | -3 | 79 | 0.1978 | 0.6273 | 0.0279 | 0.996 | 0.0000 |
| c1_maceles_q_seed42 | mace | 42 | -2 | 117 | 0.3407 | 0.0768 | 0.0198 | 0.994 | 0.0017 |
| c1_maceles_q_seed42 | mace | 42 | -1 | 86 | 0.2080 | 0.0900 | 0.0245 | 0.998 | 0.0000 |
| c1_maceles_q_seed42 | mace | 42 | +0 | 127 | 0.9788 | 0.5164 | 0.0814 | -0.123 | 0.2515 |
| c1_maceles_q_seed42 | mace | 42 | +1 | 114 | 1.6861 | 1.1511 | 0.1221 | -0.137 | 0.5120 |
| c1_mace_q_seed43 | mace | 43 | -3 | 79 | 0.9332 | 0.2629 | 0.0355 | 0.990 | 0.0000 |
| c1_mace_q_seed43 | mace | 43 | -2 | 117 | 0.0973 | 0.1024 | 0.0247 | 0.992 | 0.0010 |
| c1_mace_q_seed43 | mace | 43 | -1 | 86 | 0.2026 | 0.1191 | 0.0327 | 0.999 | 0.0000 |
| c1_mace_q_seed43 | mace | 43 | +0 | 127 | 0.5222 | 0.5526 | 0.0883 | -0.159 | 0.2525 |
| c1_mace_q_seed43 | mace | 43 | +1 | 114 | 2.3646 | 1.2272 | 0.1302 | -0.160 | 0.5884 |
| c1_maceles_q_seed43 | mace | 43 | -3 | 79 | 0.3563 | 0.6018 | 0.0271 | 0.994 | 0.0000 |
| c1_maceles_q_seed43 | mace | 43 | -2 | 117 | 0.2736 | 0.0705 | 0.0182 | 0.999 | 0.0000 |
| c1_maceles_q_seed43 | mace | 43 | -1 | 86 | 0.2652 | 0.0673 | 0.0243 | 0.999 | 0.0000 |
| c1_maceles_q_seed43 | mace | 43 | +0 | 127 | 0.4707 | 0.4827 | 0.0862 | -0.115 | 0.2515 |
| c1_maceles_q_seed43 | mace | 43 | +1 | 114 | 1.0920 | 1.1118 | 0.1314 | 0.045 | 0.5884 |

The selection regret is computed only among the held-out single-point
frames for that charge state. It is not a relaxed global-minimum score.
No pooled architecture ranking is calculated by this script.
