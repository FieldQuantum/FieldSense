"""ASE calculator: neighbour graph, autograd forces and stress, rotation averaging."""
from __future__ import annotations

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress

from .model import R_CUT, FSModel
from .weights import load_model

MAX_NEIGHBORS = 120
# Cap rule at the 120-neighbour limit: "shell-keep" (default since 0.5.1) keeps the whole shell
# tied (within TIE_TOL) with the 120th neighbour, so a sender can have more than 120 edges;
# "rank" (0.1.0 behaviour) keeps exactly the first 120 in sort order.
CAP_MODE = "shell-keep"
TIE_TOL = 1e-5  # Angstrom


def set_precision():
    """float32 network, TF32 off."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def wrap_positions(atoms):
    """fractional coordinates f = solve(L^T, x^T); f - floor(f); back to Cartesian (float64)."""
    pos, cell = atoms.get_positions(), np.asarray(atoms.cell[:], dtype=np.float64)
    if not atoms.pbc.any():
        return pos
    f = np.linalg.solve(cell.T, pos.T).T
    f[:, atoms.pbc] -= np.floor(f[:, atoms.pbc])
    return f @ cell


def _search_images(pos, cell, reach):
    """All (s, r, S) with |S_i| <= reach_i and |x_r - x_s + S L| < R_CUT, excluding s == r with S = 0."""
    grids = [np.arange(-k, k + 1) for k in reach]
    shifts = np.array(np.meshgrid(*grids, indexing="ij")).reshape(3, -1).T
    out = []
    for sh in shifts:
        v = pos[None, :, :] - pos[:, None, :] + sh @ cell
        d = np.linalg.norm(v, axis=-1)
        ok = d < R_CUT
        if not sh.any():
            np.fill_diagonal(ok, False)
        s, r = np.nonzero(ok)
        if len(s):
            out.append((s, r, np.repeat(sh[None], len(s), 0), d[s, r]))
    if not out:
        z = np.zeros(0, dtype=np.int64)
        return z, z, np.zeros((0, 3), dtype=np.int64), np.zeros(0)
    s, r, S, d = (np.concatenate(x) for x in zip(*out))
    return s.astype(np.int64), r.astype(np.int64), S.astype(np.int64), d


def _candidates(pos, cell, pbc):
    """Periodic images to search: |S_i| <= ceil(R_CUT / h_i) + 1, h_i = V / |a_j x a_k| (plane spacing).

    Wrapped positions have fractional differences in (-1, 1), hence the +1; this range provably contains
    every image within R_CUT."""
    reach = np.zeros(3, dtype=int)
    if pbc.any():
        vol = abs(np.linalg.det(cell))
        for i in range(3):
            if pbc[i]:
                area = np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3]))
                reach[i] = int(np.ceil(R_CUT * area / vol)) + 1
    return _search_images(pos, cell, reach)


def build_graph(atoms):
    """Wrapped positions; directed edges (s, r, S) within 6 A; 120 nearest per sender
    (CAP_MODE "shell-keep": plus any neighbours tied with the 120th within TIE_TOL).

    Deterministic order and cap: sort by (sender, distance, receiver, S_x, S_y, S_z).
    Returns float64 positions, float64 cell, senders, receivers, integer shifts.
    """
    pos, cell, pbc = wrap_positions(atoms), np.asarray(atoms.cell[:], dtype=np.float64), np.asarray(atoms.pbc)
    s, r, S, d = _candidates(pos, cell, pbc)
    order = np.lexsort((S[:, 2], S[:, 1], S[:, 0], r, d, s))
    s, r, S, d = s[order], r[order], S[order], d[order]
    start = np.searchsorted(s, s, side="left"); rank = np.arange(len(s)) - start
    keep = rank < MAX_NEIGHBORS
    if CAP_MODE != "rank":
        assert CAP_MODE == "shell-keep", CAP_MODE
        count = np.searchsorted(s, s, side="right") - start
        over = count > MAX_NEIGHBORS
        if over.any():
            dk = np.full(len(s), np.inf); dk1 = np.full(len(s), np.inf)
            dk[over] = d[start[over] + MAX_NEIGHBORS - 1]; dk1[over] = d[start[over] + MAX_NEIGHBORS]
            tied = over & (dk1 - dk <= TIE_TOL)
            keep = np.where(tied, d <= dk + TIE_TOL, keep)
    return pos, cell, s[keep], r[keep], S[keep]


def _rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


AXES = ((0.0, 0.0), (0.0, np.pi), (0.0, np.pi / 2), (np.pi / 2, np.pi / 2), (np.pi, np.pi / 2), (-np.pi / 2, np.pi / 2))


def rotations(nrot: int) -> np.ndarray:
    """R = Rz(alpha) Ry(beta) Rz(gamma), axes outer, gamma_k = 2 pi k / (nrot/6) inner."""
    if nrot == 1:
        return np.eye(3)[None]
    if nrot % 6:
        raise ValueError("nrot must be 1 or a multiple of 6")
    gammas = 2 * np.pi * np.arange(nrot // 6) / (nrot // 6)
    return np.array([_rz(al) @ _ry(be) @ _rz(g) for al, be in AXES for g in gammas])


class FSCalculator(Calculator):
    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, weights, device="cpu", nrot=12, rotations_per_pass=None, stress_mode="sym", **kw):
        super().__init__(**kw)
        set_precision()
        self.device = torch.device(device)
        self.model: FSModel = load_model(weights, device=self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.rot = rotations(nrot)
        self.rotations_per_pass = rotations_per_pass or len(self.rot)
        self.stress_mode = stress_mode  # "sym" = (G + G^T)/2, "raw" = G

    def evaluate(self, atoms):
        pos, cell, s, r, S = build_graph(atoms)
        out_e, out_f, out_s = [], [], []
        for k0 in range(0, len(self.rot), self.rotations_per_pass):
            Rs = self.rot[k0:k0 + self.rotations_per_pass]
            e, f, g, vol = self._forward(atoms.numbers, pos, cell, s, r, S, Rs, bool(atoms.pbc.any()))
            for i, R in enumerate(Rs):
                out_e.append(e[i])
                out_f.append(f[i] @ R)
                if vol > 0:
                    sig = g[i] / vol
                    if self.stress_mode == "sym":
                        sig = 0.5 * (sig + sig.T)
                    out_s.append(R.T @ sig @ R)
        energy = float(np.mean(out_e))
        forces = np.mean(out_f, axis=0)
        stress = full_3x3_to_voigt_6_stress(np.mean(out_s, axis=0)) if out_s else np.zeros(6)
        return energy, forces, stress

    def _forward(self, numbers, pos, cell, s, r, S, Rs, pbc):
        """One batched pass over rotations; E, F = -dE/dx, G = dE/d(strain)."""
        dev, k, n = self.device, len(Rs), len(numbers)
        Rt = torch.tensor(np.asarray(Rs), dtype=torch.float64)
        pos_r = torch.einsum("ni,kji->knj", torch.tensor(pos), Rt).to(torch.float32)  # x R^T
        cell_r = torch.einsum("ai,kji->kaj", torch.tensor(cell), Rt).to(torch.float32)  # L R^T
        pos_r, cell_r = pos_r.to(dev), cell_r.to(dev)
        pos_r.requires_grad_(True)
        strain = torch.zeros((k, 3, 3), device=dev, requires_grad=True)
        si = torch.as_tensor(s, device=dev)
        ri = torch.as_tensor(r, device=dev)
        sh = torch.as_tensor(S, device=dev, dtype=torch.float32)
        vec = pos_r[:, ri] - pos_r[:, si] + torch.einsum("ea,kaj->kej", sh, cell_r)
        vec = vec + torch.einsum("kei,kij->kej", vec, strain)  # v (I + eps)
        E = len(s)
        offs = (torch.arange(k, device=dev) * n)[:, None]
        senders = (si[None] + offs).reshape(-1)
        receivers = (ri[None] + offs).reshape(-1)
        shifts = torch.as_tensor(S, device=dev, dtype=torch.long).repeat(k, 1)
        ctx = FSModel.topology(senders, receivers, shifts, k * n)
        z = torch.as_tensor(numbers, device=dev, dtype=torch.long).repeat(k)
        graph = torch.arange(k, device=dev).repeat_interleave(n)
        energy = self.model(z, vec.reshape(k * E, 3), senders, receivers, graph, k, ctx)
        gx, ge = torch.autograd.grad(energy.sum(), (pos_r, strain))
        vol = abs(float(np.linalg.det(cell))) if pbc else 0.0
        return (energy.detach().double().cpu().numpy(), (-gx).double().cpu().numpy(),
                ge.double().cpu().numpy(), vol)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        e, f, s = self.evaluate(self.atoms)
        self.results = {"energy": e, "free_energy": e, "forces": f, "stress": s}


def predict_batch(model: FSModel, atoms_list, device="cpu", stress_mode="sym"):
    """Single-call (no rotation averaging) E, F, Voigt stress for several structures in one forward pass.

    Same mathematics as FSCalculator with nrot=1; only the batching differs."""
    dev = torch.device(device)
    pos_l, cell_l, s_l, r_l, S_l, z_l, n_l = [], [], [], [], [], [], []
    off = 0
    for atoms in atoms_list:
        pos, cell, s, r, S = build_graph(atoms)
        pos_l.append(pos); cell_l.append(cell); s_l.append(s + off); r_l.append(r + off); S_l.append(S)
        z_l.append(atoms.numbers); n_l.append(len(atoms)); off += len(atoms)
    k = len(atoms_list)
    n_atoms = torch.as_tensor(n_l, device=dev)
    graph = torch.arange(k, device=dev).repeat_interleave(n_atoms)
    e_count = torch.as_tensor([len(x) for x in s_l], device=dev)
    edge_graph = torch.arange(k, device=dev).repeat_interleave(e_count)
    pos_t = torch.as_tensor(np.concatenate(pos_l), dtype=torch.float32, device=dev).requires_grad_(True)
    cell_t = torch.as_tensor(np.stack(cell_l), dtype=torch.float32, device=dev)
    strain = torch.zeros((k, 3, 3), device=dev, requires_grad=True)
    si = torch.as_tensor(np.concatenate(s_l), device=dev); ri = torch.as_tensor(np.concatenate(r_l), device=dev)
    sh_l = torch.as_tensor(np.concatenate(S_l), device=dev)
    vec = pos_t[ri] - pos_t[si] + torch.einsum("ea,eaj->ej", sh_l.to(torch.float32), cell_t[edge_graph])
    vec = vec + torch.einsum("ei,eij->ej", vec, strain[edge_graph])
    ctx = FSModel.topology(si, ri, sh_l, off)
    z = torch.as_tensor(np.concatenate(z_l), device=dev, dtype=torch.long)
    energy = model(z, vec, si, ri, graph, k, ctx)
    gx, ge = torch.autograd.grad(energy.sum(), (pos_t, strain))
    e = energy.detach().double().cpu().numpy(); f = (-gx).double().cpu().numpy(); g = ge.double().cpu().numpy()
    out, o = [], 0
    for i, atoms in enumerate(atoms_list):
        vol = abs(np.linalg.det(cell_l[i])) if atoms.pbc.any() else 0.0
        if vol > 0:
            sig = g[i] / vol
            if stress_mode == "sym":
                sig = 0.5 * (sig + sig.T)
            st = full_3x3_to_voigt_6_stress(sig)
        else:
            st = np.zeros(6)
        out.append((float(e[i]), f[o:o + n_l[i]], st)); o += n_l[i]
    return out
