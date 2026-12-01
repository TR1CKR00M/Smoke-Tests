# Polar C1 held-out result (seed 42)

The guarded continuation of the original PolarMACE fine-tune completed. The raw
model was evaluated on the frozen primary C1 test set (523 fixed-cell
single-point frames; test SHA256
`7a9070f1abe0506ebfa1a0dbc033cda8f8ccec246805ad3ef2a5af85654e6826`). The
validation energy offset was fitted only on the validation split, separately
for each charge. Raw cross-charge energies are not calibrated formation
energies.

| q | Frames | Offset-corrected energy MAE (eV) | Force component RMSE (eV/Å) | Within-q Spearman | Minimum-selection regret (eV) | Max charge-sum error (e) |
|---:|---:|---:|---:|---:|---:|---:|
| −3 | 79 | 0.1535 | 0.0426 | 0.9915 | 0.0000 | 6.4×10⁻⁷ |
| −2 | 117 | 0.0916 | 0.0209 | 0.9004 | 0.0005 | 6.6×10⁻⁷ |
| −1 | 86 | 0.0905 | 0.0256 | 0.9923 | 0.0000 | 7.6×10⁻⁷ |
| 0 | 127 | 0.1867 | 0.0600 | 0.3220 | 0.2525 | 7.2×10⁻⁷ |
| +1 | 114 | 0.4464 | 0.0635 | 0.6662 | 0.1047 | 5.5×10⁻⁷ |

The model ranks q=−3/−2/−1 test frames strongly. The q=0 ranking is weak and
misses the lowest-energy held-out candidate by 0.253 eV. For q=+1, the selected
candidate is in the correct held-out trajectory but has 0.105 eV regret. On
this same primary split and at seed 42, that q=+1 regret is lower than the
MACE-Q/MACELES-Q baselines (0.588/0.512 eV); q=0 regret is about 0.253 eV for
all three families. This is one seed on one split, so it is not a general model
ranking.

The predicted atomic partial charges sum to the requested total charge within
about 8×10⁻⁷ e on all five charge states. This verifies Polar's charge-sum
constraint, not the spatial accuracy of its charge response. No DFT charge
density grid was available for localization validation.

This is same-charge, same-cell held-out testing: all five q values occur in
training. It does not test charge-state transfer, defect-type transfer, cell
size transfer, formation energies, or relaxed ground-state minima.

## Provenance

- Fine-tune/recovery/held-out jobs: `33260051_2` (timed out at 4 h), `33260098`
  (completed exit 0), `33260146_2` (completed exit 0).
- Raw model SHA256: `e46dbab0dee7d28d68bf7067c92bce4e8f01556f50e9d04a72f7f8a58ce82a4c`.
- Metrics SHA256: `dcaf7324b08335584fbae0b83901fe4db30349cbf79b82d3a3563b27a0401b7f`.
- Prediction CSV SHA256: `a02066a57496e700db72e9cba3b08cf7a8efebc60fa3d66ef5ddedddc0fcd6e9`.
- Training output SHA256: `d8d8dea910c79bd167df2649dd82f54863d7d8e910ff8555cd7942ea9bbd2a6f`.
- Each listed artifact's local hash matches its Rockfish copy.
- Optional TorchScript compilation failed on an `o3.Irreps` annotation. The raw
  `.model` file loaded successfully through `mace_polar` for held-out inference.
