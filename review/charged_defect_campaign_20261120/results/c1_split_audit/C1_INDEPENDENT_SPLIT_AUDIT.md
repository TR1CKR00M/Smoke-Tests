# C1 independent trajectory-split audit

Results remain separated by test split; frame metrics are not pooled.
This is fixed-cell, single-point evidence and does not test charge-state,
defect-type, or size transfer. Each charge has two held-out trajectories
per split, so per-trajectory outcomes are more informative than frame count.

## Per-charge held-out metrics

| Split | Model | Seed | q | N frames | Offset E-MAE (eV) | Force RMSE (eV/Å) | Spearman | Regret (eV) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| primary | MACE-Q | 42 | -3 | 79 | 0.3308 | 0.0299 | 0.999 | 0.0000 |
| primary | MACE-Q | 42 | -2 | 117 | 0.0903 | 0.0207 | 0.963 | 0.0037 |
| primary | MACE-Q | 42 | -1 | 86 | 0.1192 | 0.0273 | 0.999 | 0.0000 |
| primary | MACE-Q | 42 | +0 | 127 | 0.4617 | 0.0800 | -0.112 | 0.2515 |
| primary | MACE-Q | 42 | +1 | 114 | 1.1261 | 0.1242 | -0.057 | 0.5884 |
| primary | MACE-LES-Q | 42 | -3 | 79 | 0.6273 | 0.0279 | 0.996 | 0.0000 |
| primary | MACE-LES-Q | 42 | -2 | 117 | 0.0768 | 0.0198 | 0.994 | 0.0017 |
| primary | MACE-LES-Q | 42 | -1 | 86 | 0.0900 | 0.0245 | 0.998 | 0.0000 |
| primary | MACE-LES-Q | 42 | +0 | 127 | 0.5164 | 0.0814 | -0.123 | 0.2515 |
| primary | MACE-LES-Q | 42 | +1 | 114 | 1.1511 | 0.1221 | -0.137 | 0.5120 |
| primary | MACE-Q | 43 | -3 | 79 | 0.2629 | 0.0355 | 0.990 | 0.0000 |
| primary | MACE-Q | 43 | -2 | 117 | 0.1024 | 0.0247 | 0.992 | 0.0010 |
| primary | MACE-Q | 43 | -1 | 86 | 0.1191 | 0.0327 | 0.999 | 0.0000 |
| primary | MACE-Q | 43 | +0 | 127 | 0.5526 | 0.0883 | -0.159 | 0.2525 |
| primary | MACE-Q | 43 | +1 | 114 | 1.2272 | 0.1302 | -0.160 | 0.5884 |
| primary | MACE-LES-Q | 43 | -3 | 79 | 0.6018 | 0.0271 | 0.994 | 0.0000 |
| primary | MACE-LES-Q | 43 | -2 | 117 | 0.0705 | 0.0182 | 0.999 | 0.0000 |
| primary | MACE-LES-Q | 43 | -1 | 86 | 0.0673 | 0.0243 | 0.999 | 0.0000 |
| primary | MACE-LES-Q | 43 | +0 | 127 | 0.4827 | 0.0862 | -0.115 | 0.2515 |
| primary | MACE-LES-Q | 43 | +1 | 114 | 1.1118 | 0.1314 | 0.045 | 0.5884 |
| split2 | MACE-Q | 42 | -3 | 91 | 0.0783 | 0.0519 | 1.000 | 0.0000 |
| split2 | MACE-Q | 42 | -2 | 78 | 0.0441 | 0.0230 | 1.000 | 0.0000 |
| split2 | MACE-Q | 42 | -1 | 76 | 0.0490 | 0.0316 | 0.994 | 0.0000 |
| split2 | MACE-Q | 42 | +0 | 149 | 0.2749 | 0.0307 | 0.995 | 0.0000 |
| split2 | MACE-Q | 42 | +1 | 98 | 0.2184 | 0.0334 | 0.957 | 0.0000 |
| split2 | MACE-LES-Q | 42 | -3 | 91 | 0.0371 | 0.0377 | 1.000 | 0.0000 |
| split2 | MACE-LES-Q | 42 | -2 | 78 | 0.0266 | 0.0161 | 0.999 | 0.0001 |
| split2 | MACE-LES-Q | 42 | -1 | 76 | 0.0443 | 0.0317 | 0.998 | 0.0000 |
| split2 | MACE-LES-Q | 42 | +0 | 149 | 0.1632 | 0.0293 | 0.998 | 0.0000 |
| split2 | MACE-LES-Q | 42 | +1 | 98 | 0.0943 | 0.0363 | 0.937 | 0.0000 |
| split2 | MACE-Q | 43 | -3 | 91 | 0.0474 | 0.0408 | 1.000 | 0.0001 |
| split2 | MACE-Q | 43 | -2 | 78 | 0.0365 | 0.0178 | 1.000 | 0.0000 |
| split2 | MACE-Q | 43 | -1 | 76 | 0.0548 | 0.0300 | 0.999 | 0.0002 |
| split2 | MACE-Q | 43 | +0 | 149 | 0.2725 | 0.0285 | 0.989 | 0.0000 |
| split2 | MACE-Q | 43 | +1 | 98 | 0.2251 | 0.0359 | 0.939 | 0.0003 |
| split2 | MACE-LES-Q | 43 | -3 | 91 | 0.0469 | 0.0395 | 1.000 | 0.0000 |
| split2 | MACE-LES-Q | 43 | -2 | 78 | 0.0320 | 0.0186 | 0.997 | 0.0001 |
| split2 | MACE-LES-Q | 43 | -1 | 76 | 0.0544 | 0.0329 | 0.996 | 0.0000 |
| split2 | MACE-LES-Q | 43 | +0 | 149 | 0.2389 | 0.0303 | 0.997 | 0.0000 |
| split2 | MACE-LES-Q | 43 | +1 | 98 | 0.1631 | 0.0383 | 0.925 | 0.0003 |

## Per-trajectory ranking and selection

| Split | Model | Seed | q | Trajectory | Frames | Spearman | Regret (eV) |
|---|---|---:|---:|---|---:|---:|---:|
| primary | MACE-Q | 42 | -3 | q-3/D_60 | 53 | 1.000 | 0.0000 |
| primary | MACE-Q | 42 | -3 | q-3/Unperturbed | 26 | 1.000 | 0.0000 |
| primary | MACE-Q | 42 | -2 | q-2/D_-20 | 49 | 0.997 | 0.0000 |
| primary | MACE-Q | 42 | -2 | q-2/D_-40 | 68 | 0.902 | 0.0037 |
| primary | MACE-Q | 42 | -1 | q-1/D_10 | 43 | 0.999 | 0.0000 |
| primary | MACE-Q | 42 | -1 | q-1/D_20 | 43 | 0.999 | 0.0000 |
| primary | MACE-Q | 42 | +0 | q+0/D_-40 | 85 | -0.293 | 0.1498 |
| primary | MACE-Q | 42 | +0 | q+0/D_50 | 42 | 1.000 | 0.0000 |
| primary | MACE-Q | 42 | +1 | q+1/D_-20 | 61 | -0.124 | 0.5884 |
| primary | MACE-Q | 42 | +1 | q+1/D_-30 | 53 | 0.060 | 0.3006 |
| primary | MACE-LES-Q | 42 | -3 | q-3/D_60 | 53 | 1.000 | 0.0000 |
| primary | MACE-LES-Q | 42 | -3 | q-3/Unperturbed | 26 | 1.000 | 0.0000 |
| primary | MACE-LES-Q | 42 | -2 | q-2/D_-20 | 49 | 0.999 | 0.0000 |
| primary | MACE-LES-Q | 42 | -2 | q-2/D_-40 | 68 | 0.973 | 0.0017 |
| primary | MACE-LES-Q | 42 | -1 | q-1/D_10 | 43 | 0.998 | 0.0000 |
| primary | MACE-LES-Q | 42 | -1 | q-1/D_20 | 43 | 1.000 | 0.0000 |
| primary | MACE-LES-Q | 42 | +0 | q+0/D_-40 | 85 | -0.339 | 0.1502 |
| primary | MACE-LES-Q | 42 | +0 | q+0/D_50 | 42 | 1.000 | 0.0000 |
| primary | MACE-LES-Q | 42 | +1 | q+1/D_-20 | 61 | -0.124 | 0.5120 |
| primary | MACE-LES-Q | 42 | +1 | q+1/D_-30 | 53 | -0.137 | 0.3500 |
| primary | MACE-Q | 43 | -3 | q-3/D_60 | 53 | 1.000 | 0.0000 |
| primary | MACE-Q | 43 | -3 | q-3/Unperturbed | 26 | 0.999 | 0.0000 |
| primary | MACE-Q | 43 | -2 | q-2/D_-20 | 49 | 0.982 | 0.0000 |
| primary | MACE-Q | 43 | -2 | q-2/D_-40 | 68 | 0.988 | 0.0010 |
| primary | MACE-Q | 43 | -1 | q-1/D_10 | 43 | 0.999 | 0.0000 |
| primary | MACE-Q | 43 | -1 | q-1/D_20 | 43 | 0.999 | 0.0000 |
| primary | MACE-Q | 43 | +0 | q+0/D_-40 | 85 | -0.348 | 0.1498 |
| primary | MACE-Q | 43 | +0 | q+0/D_50 | 42 | 0.984 | 0.0010 |
| primary | MACE-Q | 43 | +1 | q+1/D_-20 | 61 | -0.242 | 0.5884 |
| primary | MACE-Q | 43 | +1 | q+1/D_-30 | 53 | -0.036 | 0.4796 |
| primary | MACE-LES-Q | 43 | -3 | q-3/D_60 | 53 | 1.000 | 0.0000 |
| primary | MACE-LES-Q | 43 | -3 | q-3/Unperturbed | 26 | 0.998 | 0.0000 |
| primary | MACE-LES-Q | 43 | -2 | q-2/D_-20 | 49 | 0.998 | 0.0000 |
| primary | MACE-LES-Q | 43 | -2 | q-2/D_-40 | 68 | 0.999 | 0.0000 |
| primary | MACE-LES-Q | 43 | -1 | q-1/D_10 | 43 | 0.999 | 0.0000 |
| primary | MACE-LES-Q | 43 | -1 | q-1/D_20 | 43 | 1.000 | 0.0000 |
| primary | MACE-LES-Q | 43 | +0 | q+0/D_-40 | 85 | -0.342 | 0.1502 |
| primary | MACE-LES-Q | 43 | +0 | q+0/D_50 | 42 | 1.000 | 0.0000 |
| primary | MACE-LES-Q | 43 | +1 | q+1/D_-20 | 61 | 0.004 | 0.5884 |
| primary | MACE-LES-Q | 43 | +1 | q+1/D_-30 | 53 | 0.121 | 0.3500 |
| split2 | MACE-Q | 42 | -3 | q-3/D_-30 | 44 | 1.000 | 0.0000 |
| split2 | MACE-Q | 42 | -3 | q-3/D_-50 | 47 | 1.000 | 0.0000 |
| split2 | MACE-Q | 42 | -2 | q-2/D_-10 | 37 | 1.000 | 0.0000 |
| split2 | MACE-Q | 42 | -2 | q-2/D_30 | 41 | 1.000 | 0.0000 |
| split2 | MACE-Q | 42 | -1 | q-1/D_-10 | 39 | 0.999 | 0.0000 |
| split2 | MACE-Q | 42 | -1 | q-1/D_-20 | 37 | 1.000 | 0.0000 |
| split2 | MACE-Q | 42 | +0 | q+0/D_-20 | 97 | 1.000 | 0.0000 |
| split2 | MACE-Q | 42 | +0 | q+0/D_20 | 52 | 0.983 | 0.0014 |
| split2 | MACE-Q | 42 | +1 | q+1/D_-10 | 45 | 0.986 | 0.0008 |
| split2 | MACE-Q | 42 | +1 | q+1/D_0 | 53 | 0.999 | 0.0000 |
| split2 | MACE-LES-Q | 42 | -3 | q-3/D_-30 | 44 | 1.000 | 0.0000 |
| split2 | MACE-LES-Q | 42 | -3 | q-3/D_-50 | 47 | 1.000 | 0.0000 |
| split2 | MACE-LES-Q | 42 | -2 | q-2/D_-10 | 37 | 1.000 | 0.0000 |
| split2 | MACE-LES-Q | 42 | -2 | q-2/D_30 | 41 | 0.999 | 0.0000 |
| split2 | MACE-LES-Q | 42 | -1 | q-1/D_-10 | 39 | 0.999 | 0.0000 |
| split2 | MACE-LES-Q | 42 | -1 | q-1/D_-20 | 37 | 1.000 | 0.0000 |
| split2 | MACE-LES-Q | 42 | +0 | q+0/D_-20 | 97 | 1.000 | 0.0000 |
| split2 | MACE-LES-Q | 42 | +0 | q+0/D_20 | 52 | 0.994 | 0.0008 |
| split2 | MACE-LES-Q | 42 | +1 | q+1/D_-10 | 45 | 0.784 | 0.0126 |
| split2 | MACE-LES-Q | 42 | +1 | q+1/D_0 | 53 | 1.000 | 0.0000 |
| split2 | MACE-Q | 43 | -3 | q-3/D_-30 | 44 | 1.000 | 0.0000 |
| split2 | MACE-Q | 43 | -3 | q-3/D_-50 | 47 | 1.000 | 0.0000 |
| split2 | MACE-Q | 43 | -2 | q-2/D_-10 | 37 | 1.000 | 0.0000 |
| split2 | MACE-Q | 43 | -2 | q-2/D_30 | 41 | 1.000 | 0.0000 |
| split2 | MACE-Q | 43 | -1 | q-1/D_-10 | 39 | 1.000 | 0.0000 |
| split2 | MACE-Q | 43 | -1 | q-1/D_-20 | 37 | 1.000 | 0.0000 |
| split2 | MACE-Q | 43 | +0 | q+0/D_-20 | 97 | 1.000 | 0.0000 |
| split2 | MACE-Q | 43 | +0 | q+0/D_20 | 52 | 0.919 | 0.0028 |
| split2 | MACE-Q | 43 | +1 | q+1/D_-10 | 45 | 0.809 | 0.0126 |
| split2 | MACE-Q | 43 | +1 | q+1/D_0 | 53 | 0.997 | 0.0003 |
| split2 | MACE-LES-Q | 43 | -3 | q-3/D_-30 | 44 | 1.000 | 0.0000 |
| split2 | MACE-LES-Q | 43 | -3 | q-3/D_-50 | 47 | 1.000 | 0.0000 |
| split2 | MACE-LES-Q | 43 | -2 | q-2/D_-10 | 37 | 1.000 | 0.0000 |
| split2 | MACE-LES-Q | 43 | -2 | q-2/D_30 | 41 | 1.000 | 0.0000 |
| split2 | MACE-LES-Q | 43 | -1 | q-1/D_-10 | 39 | 0.999 | 0.0000 |
| split2 | MACE-LES-Q | 43 | -1 | q-1/D_-20 | 37 | 1.000 | 0.0000 |
| split2 | MACE-LES-Q | 43 | +0 | q+0/D_-20 | 97 | 1.000 | 0.0000 |
| split2 | MACE-LES-Q | 43 | +0 | q+0/D_20 | 52 | 0.979 | 0.0019 |
| split2 | MACE-LES-Q | 43 | +1 | q+1/D_-10 | 45 | 0.795 | 0.0201 |
| split2 | MACE-LES-Q | 43 | +1 | q+1/D_0 | 53 | 0.999 | 0.0003 |

Per-trajectory regret is the DFT energy gap between the model-selected
and DFT-selected frame within that held-out trajectory. It is not a
relaxed minimum. See the adjacent CSVs for input hashes and frame IDs.
