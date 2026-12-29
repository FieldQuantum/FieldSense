# FieldSense: statement

FieldSense (version 0.5.1, `fsmodel-130m` in file names) is a 130M-parameter attention-based
machine-learning interatomic potential for inorganic materials. This repository is a standalone
inference implementation; it depends only on PyTorch, NumPy and ASE. Energies are predicted per
atom; forces and stress are gradients of the energy for a fixed neighbor graph. Inference averages
over 12 fixed rotations of each structure.

The neighbor graph includes every periodic image within 6 Å. Each atom keeps its 120 nearest
neighbors; 120 is a nominal cut, not a strict maximum: if the 120th neighbor is tied in distance
(within 1e-5 Å) with the next ones, the whole tied shell is kept, so an atom can have more than
120 neighbors. Version 0.5.1 differs from 0.5 only in this tie handling (0.5 cut a tied shell by
sort order). Both versions use the same weights.

## Training data

The model was trained on OMat24 and then fine-tuned on MPtrj and sAlex (training and
validation splits). No other data were used.

## Benchmark use (Matbench Discovery)

- The released weights are the final step of the last fine-tuning run. They were not picked among
  checkpoints by benchmark score.
- Hyperparameter choices for fine-tuning referred to benchmark results on WBM and PhononDB.
- The number of rotations was checked on a WBM subset with an earlier fine-tuned model (1, 6, 12
  and 24 rotations); 12 was kept.
- With the weights fixed, inference settings were compared on the full PhononDB κ-103 set: three
  ways of handling ties at the 120-neighbor cut, and automatic (symmetry-dependent) versus always
  plus-minus displacements. These results informed the choice of keeping the whole tied shell and
  of plus-minus displacements. The three ways of handling ties gave the same F1 on a WBM subset.
- A single-rotation molecular dynamics run was also evaluated for comparison. The submitted
  molecular dynamics results use 12 rotations, like all other tasks.

A paper describing the model is in preparation.
