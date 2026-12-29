# FieldSense

Inference code (ASE calculator) for the FieldSense machine-learning interatomic potential
(130M parameters). The Python package is `fsmodel`.

## Install

```bash
git clone https://github.com/FieldQuantum/FieldSense.git
pip install ./FieldSense
```

Dependencies: torch, numpy, ase. To reproduce benchmark results, check out the commit pinned in the
benchmark entry before installing. The package version is `fsmodel.__version__`.

## Weights

`fsmodel-130m-v0.5.pt` on Hugging Face (`FieldQuantum/FieldSense`), SHA-256
`9beda9d77eae9cd7be1740005c30e42917c96f4d5c27ea07a5d3076ea6e59551`. Versions 0.5 and 0.5.1 of
this code use the same weights.

## Use

```python
import torch
from ase.build import bulk
from fsmodel import FSCalculator

device = "cuda" if torch.cuda.is_available() else "cpu"
atoms = bulk("Si", "diamond", a=5.43)
atoms.calc = FSCalculator("fsmodel-130m-v0.5.pt", device=device, nrot=12, rotations_per_pass=3)

print(atoms.get_potential_energy())  # eV
print(atoms.get_forces())  # eV/Å
print(atoms.get_stress())  # eV/Å^3, Voigt order
```

- Forces and stress are derivatives of the energy for a fixed neighbor graph.
- `nrot=12` averages over 12 fixed rotations of the structure (the setting used for all benchmark
  results); `nrot=1` is a single evaluation.
- `rotations_per_pass` sets how many rotations go through one forward pass. It only bounds GPU
  memory on large cells; the average is the same. Without it, all 12 rotations go in one pass.
- Neighbor graph: all periodic images within 6 Å, the 120 nearest neighbors per atom. 120 is a
  nominal cut: if the 120th neighbor is tied in distance (within 1e-5 Å) with the next ones, the
  whole tied shell is kept, so an atom can have more than 120 neighbors (0.5.1; earlier versions
  cut the tie by sort order).

## Limits

- Where an atom has more than 120 neighbors within 6 Å (for example diamond, BN or strongly
  compressed metals), a small strain or displacement can change which neighbors are kept. The
  energy can then jump, and forces and stress do not describe that jump.
- Results for elements missing from the training data (for example Po, At, Rn, Fr, Ra and those
  beyond Pu) are unreliable; the code does not check for them. Atomic numbers above 117 raise an
  error.
- If any direction is periodic, the cell needs three linearly independent vectors.

## Tests

```bash
python tests/test_graph.py [WEIGHTS]   # neighbor graph against ASE; with weights, batched vs single evaluation
python tests/test_cap.py               # tied shells at the 120-neighbor cut are kept whole
```

## License

Code: [Apache-2.0](LICENSE). Model weights (distributed separately): Apache-2.0.

See [STATEMENT.md](STATEMENT.md) for a short statement about the model and its evaluation.
