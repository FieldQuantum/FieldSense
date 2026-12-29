"""Unit test: shell-keep cap (0.5.1) keeps exactly {d <= d_120 + TIE_TOL} for every sender over the cap."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from ase.build import bulk
import fsmodel.calculator as C


def test(seed=0):
    rng = np.random.default_rng(seed); fails = 0; tied = 0
    cases = [bulk("Cu", "fcc", a=2.9) * (2, 2, 2), bulk("Fe", "bcc", a=2.4) * (2, 2, 2), bulk("NaCl", "rocksalt", a=4.6) * (2, 2, 2)]
    for k in range(6):
        x = cases[k % 3].copy()
        if k >= 3: x.rattle(0.02, seed=int(rng.integers(1 << 30)))
        pos, cell, s, r, S = C.build_graph(x)
        d = np.linalg.norm(pos[r] + S @ cell - pos[s], axis=1)
        mm = C.MAX_NEIGHBORS; C.MAX_NEIGHBORS = 10**9; _, _, s0, r0, S0 = C.build_graph(x); C.MAX_NEIGHBORS = mm
        d0 = np.linalg.norm(pos[r0] + S0 @ cell - pos[s0], axis=1)
        for i in range(len(x)):
            di = np.sort(d0[s0 == i]); n_i = (s == i).sum()
            want = len(di) if len(di) <= mm else int((di <= di[mm - 1] + C.TIE_TOL).sum())
            tied += want > mm
            if n_i != want or (len(di) > mm and d[s == i].max() > di[mm - 1] + C.TIE_TOL): fails += 1
    print(f"test_cap: {fails} failing senders, {tied} senders with a tied shell kept beyond {C.MAX_NEIGHBORS}"); return fails == 0 and tied > 0


if __name__ == "__main__":
    sys.exit(0 if test() else 1)
