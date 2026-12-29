"""Unit test: build_graph edge set == ASE neighbor_list brute force on random skewed cells (cap disabled)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list
import fsmodel.calculator as C

def random_cell(rng):
    while True:
        L = rng.uniform(2.5, 9.0, 3); ang = np.radians(rng.uniform(20, 160, 3))
        a, b, c = L; al, be, ga = ang
        cx = c * np.cos(be); cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga); cz2 = c * c - cx * cx - cy * cy
        if cz2 > 0.5:
            return np.array([[a, 0, 0], [b * np.cos(ga), b * np.sin(ga), 0], [cx, cy, np.sqrt(cz2)]])

def test(n_cases=300, seed=0):
    rng = np.random.default_rng(seed); C.MAX_NEIGHBORS = 10**9; fails = 0; edges = 0
    for k in range(n_cases):
        cell = random_cell(rng); n = int(rng.integers(1, 9)); pbc = rng.random(3) < 0.85 if k % 5 == 0 else np.ones(3, bool)
        frac = rng.random((n, 3)); frac[0] = 0.0
        if k % 7 == 0: frac[-1] = 1.0 - 1e-9  # atom on the cell face
        atoms = Atoms("Cu" * n if n else "", scaled_positions=frac, cell=cell, pbc=pbc)
        pos, cell64, s, r, S = C.build_graph(atoms)
        ref = Atoms(positions=pos, cell=cell64, pbc=pbc)
        i, j, SS = neighbor_list("ijS", ref, C.R_CUT, self_interaction=False)
        mine = set(zip(s.tolist(), r.tolist(), map(tuple, S.tolist()))); theirs = set(zip(i.tolist(), j.tolist(), map(tuple, SS.tolist())))
        edges += len(theirs)
        if mine != theirs:
            fails += 1; print("FAIL", k, "cellpar", np.round(ref.cell.cellpar(), 2), "pbc", pbc, "n", n, len(mine), len(theirs), len(theirs - mine), len(mine - theirs))
    print(f"test_graph: {n_cases - fails}/{n_cases} cases identical to ASE, {edges} reference edges"); return fails == 0



def test_batch_consistency(weights):
    """predict_batch == FSCalculator(nrot=1) per structure (same math, different batching)."""
    from ase.build import bulk
    from fsmodel import FSCalculator
    from fsmodel.calculator import predict_batch
    c = FSCalculator(weights, nrot=1)
    xs = [bulk("NaCl", "rocksalt", a=5.64), bulk("Si", "diamond", a=5.43) * (1, 1, 2), bulk("Cu", "fcc", a=3.6)]
    for x in xs: x.rattle(0.03, seed=1)
    b = predict_batch(c.model, xs)
    worst = 0.0
    for x, (e, f, s) in zip(xs, b):
        e1, f1, s1 = c.evaluate(x); worst = max(worst, abs(e - e1) / len(x), float(np.abs(f - f1).max()), float(np.abs(s - s1).max()))
    print("test_batch_consistency: worst diff", worst); return worst < 1e-5


if __name__ == "__main__":
    ok = test()
    if len(sys.argv) > 1: ok = test_batch_consistency(sys.argv[1]) and ok
    sys.exit(0 if ok else 1)
