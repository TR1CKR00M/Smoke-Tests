# Architecture comparison: MACE foundations, MACE-ER, ERStream, DPA4C-ER

## The distinction that matters

“ERStream” names an execution strategy. It does not denote an additional
potential family and does not replace a trained checkpoint. “MACE-ER” and
“DPA4C-ER” name the charge-aware potentials that ERStream can execute.

For a learned-charge model, each local atom network predicts a raw charge.
The charges are projected so their sum equals the input system charge, then a
global periodic electrostatic calculation couples the whole cell. Ordinary
autograd retains the local network's activations while differentiating through
that global solve. ERStream divides atoms into spatial tiles, computes local
outputs, keeps the charge and electrostatic adjoint across the solve, and
recomputes local activations to form forces, virials and the pair-response
tensor behind Born effective charges. The intended energy and trained
parameters do not change; floating-point reduction order can.

## How this differs from our MACE foundation checkpoints

Our foundation baselines are pretrained MACE models whose learned short-range
energy/force functions are applied to each local environment. The inspected
checkpoints include MACE-MH-1 (6.44M parameters, 2 interaction layers, 6 Å
cutoff), MACE-MPA-0-Medium (9.06M, 2 layers, 6 Å), and MACE-OMAT-0-Medium
(9.06M, 2 layers, 6 Å). These are general-purpose pretrained models; the
pretraining domains and energy references differ from the PBE charged-defect
data. Charge-aware behavior is not implied by a MACE name alone.

MACE-POLAR-1-M is a closer comparator: it is a 15.24M-parameter, two-layer
PolarMACE checkpoint with field/multipole/electrostatic features and a charge
constraint. Its periodic-mode charges sum to the supplied total charge. It is
still a distinct pretrained potential and its atomic reference energies do
not match the PBE pseudopotential energy zero. Our local C1 Polar checkpoint
is a fine-tuned diagnostic on the frozen primary split.

| Family | Learned representation | Charge/electrostatic treatment | Initialization and role |
|---|---|---|---|
| MACE-MH-1 / MPA-0 / OMAT-0 | General pretrained MACE, 2 interaction layers, 6 Å cutoff | No atomic learned-charge head in the baseline; local energy/force evaluation | Foundation zero-shot baselines; OMAT is the initialization for the new ER fine-tune |
| MACE-POLAR-1-M | Pretrained PolarMACE, 2 layers, 15.24M parameters | Polar/field and multipole features; constrained charge prediction | Separate foundation potential; the local C1 checkpoint is fine-tuned on our split |
| MACE-Q | MACE with a graph-level categorical total-charge feature | No explicit atomwise charge-sum constraint in this C1 model | Two-seed from-scratch charge-conditioned baseline |
| MACELES-Q | MACELES with a graph-level total-charge feature and latent-charge output | Audited latent-charge sum is not constrained to physical total charge; response has not been validated against a charge-density reference | Two-seed from-scratch baseline; not equivalent to projected-charge PME |
| MACE-ER-T1 / T2 | Compact 32-channel MACE; one 6 Å interaction or two 4 Å interactions | Learned raw charges, exact total-charge projection, explicit PME/Ewald solve | Paper architectures retrained on frozen C1 data; T1/T2 are not foundation checkpoints |
| DPA4C-ER | DeePMD DPA4C; 32 descriptor channels, `lmax=2`, 5.5 Å cutoff, Bessel basis with 16 radial functions and 4 radial modes; SiLU energy fitting layers [128,128,128] | Learned raw charges from shared descriptor, [64,64] SiLU charge head, total-charge projection and 16³ PME mesh (`α=0.5`) | Independent non-MACE backbone, retrained on the same C1 data; explicit charge-spin descriptor embedding disabled for conditioning parity |
| ERStream | No potential weights or energy function of its own | Streams tiles around the global solve and rematerializes local activations for forces/response | Execution engine; it preserves the chosen potential rather than being a model family |

The preprint's MACE-ER is a compact energy/force-trained charge-aware
potential, not a foundation checkpoint. It jointly learns short-range
features and raw charges without charge labels; the charge projection
enforces the supplied total charge and PME/Ewald supplies explicit long-range
electrostatics. This is a stronger physical constraint than the historical
MACELES-Q latent-charge output in our C1 implementation, whose charge sum was
measured but not constrained. T1 uses one 32-channel MACE interaction with a 6 Å cutoff.
T2 uses two 32-channel interactions with a 4 Å cutoff each, giving an 8 Å
message-passing reach. The learned charge field and global solve distinguish
it from our short-range foundation baselines; the compact architecture and
target-data training distinguish it from our large pretrained checkpoints.
Its standard conditioning is total charge, with no explicit total-spin
embedding; the charged-defect DFT labels use a campaign-assigned multiplicity
convention. This is a meaningful input-feature difference from POLAR and
should remain explicit when explaining any performance gap.

DPA4C-ER uses the DeePMD DPA4C descriptor and fitting network, with a learned
charge branch and explicit long-range term. It is not a MACE model. This is a
useful architecture-level comparison and needs its own environment because
DeepMD-kit 3.2 requires PyTorch 2.11 and DPA's optional charge-spin embedding
uses a different stack. The pinned DeepMD-LR source supports Python 3.11–3.13;
its packaged DeepMD operators are CPU-only, but its uncompressed path can use
Torch and PME on CUDA. The optimized ERStream DPA4C kernels require a separate
native build and are outside the model-accuracy experiment. Our DPA arm uses
the same C1 charge conditioning as MACE-ER (charge-spin descriptor embedding
disabled), a 5.5 Å cutoff, α=0.5, and a 16³ PME mesh. Its local backbone and
fitting head remain architecturally distinct from MACE.

## Direct fine-tuning and what it can establish

The proposed OMAT-0-Medium → MACE-ER arm transfers the compatible medium MACE
backbone and initializes a new charge head, then jointly fine-tunes on the
same C1 training and validation structures as MACE-POLAR C1. It tests whether
a known foundation backbone can adapt when explicit charge response and PME
are added. It is not the paper's compact T1/T2 architecture, and it cannot be
described as author ER pretraining. It should be compared against both the
zero-shot OMAT baseline and the from-scratch ER arms.

For the fixed defect cell, T1 uses α=0.4 with its 6 Å cutoff, while T2 uses
α=0.6 with its 4 Å cutoff. The MACE-ER implementation refuses α values that
leave a long real-space tail the local network cannot represent. This follows
the documented cutoff-aware α rule; it is a recorded numerical setting when
interpreting T1/T2 differences.

The MACE-ER source also describes an SR → charge-head-only → joint-fine-tune
curriculum. That is a separate training curriculum and would need its own arm
if it is compared; it should not be quietly mixed into the direct C1 FT arm.
The direct fine-tune is selected here to match our existing one-step Polar C1
fine-tune protocol.

## Interpretation limits

- An exact total-charge sum is a constraint check, not evidence of correct
  spatial charge localization.
- Energy/force accuracy and structural relaxation agreement on one defect,
  one cell, and a same-charge held-out split do not establish defect transfer,
  charge-state transfer, cell-size transfer, or formation-energy accuracy.
- Born pair-response availability does not validate the predicted Born tensor.
  Our current defect input lacks DFPT/Born labels and an independently
  validated dielectric tensor.
- In the pinned MACE-ER runtime, the engine Born path requires a one-hop local
  charge head. The standard two-layer T2 and OMAT-initialized two-layer fine-
  tune are refused. The documented full-Jacobian reference path requires a
  cell edge longer than `2 × receptive_hops × r_max`; the C1 cell's shortest
  edge is about 11.45 Å, below the 16 Å requirement for T2 (`r_max=4 Å`, two
  hops). Those response results are recorded as unsupported by this engine in
  this cell, while their force/energy and relaxation results remain usable.
  The preprint's 300-million-atom Born-response result is for one-layer T1;
  its T2 result is a force-call speedup.
- The preprint's B200/RTX 5090 capacity and B200 protein speedup claims are
  hardware- and workload-specific. The Rockfish calculations here use a single
  L40S and do not reproduce those benchmarks; the large-system results cannot
  be inferred from these small defect cells.
- Report architecture/parameter comparisons from exact checkpoint metadata;
  do not call the new adapted model “MACE-ER-T1/T2” unless it uses the
  corresponding compact architecture and training setup.
- The DPA4C reference evaluator is not ERStream's memory-bounded streaming
  implementation. Accuracy/relaxation results therefore compare the trained
  DPA4C-ER potential, not the ERStream kernel's scaling performance.
