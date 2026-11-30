# Continuous-Q charge-transfer preflight

Slurm job `33260426` completed with exit code 0 on Rockfish. A one-epoch MACE
fit using a continuous scalar `total_charge` embedding and categorical
`total_spin` embedding loaded successfully; held-out inference on unseen q=−2
frames produced finite energies and forces and wrote the complete prediction
and metrics files. The copied model, metrics, predictions, and training output
match their Rockfish SHA256 hashes.

The run contains only one training epoch. Its 16.7 eV raw energy MAE, force
RMSE, ranking, and selection regret are smoke outputs, not accuracy results;
they are excluded from C2 benchmark interpretation. The full 20-fit
MACE-Q/MACELES-Q array (`33260438`) and afterok evaluation array (`33260439`)
are the benchmark runs.
