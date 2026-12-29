"""FS network (130M configuration).

Inputs are a flat batch of one or more structures: atomic numbers, edge vectors,
edge endpoints and the graph index of every atom. Output: one energy per graph.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

R_CUT = 6.0
D_LATENT, D_NODE, D_EDGE, HEADS = 184, 1024, 256, 8
N_BLOCKS = 16
N_SPECIES = 119


def cutoff_weight(length: torch.Tensor) -> torch.Tensor:
    """c(u) = (1-u)^3 (1 + 3u + 6u^2 + 10u^3), u = clamp(r/6, 0, 1)."""
    u = (length / R_CUT).clamp(0.0, 1.0)
    return (1 - u).pow(3) * (1 + 3 * u + 6 * u.square() + 10 * u.pow(3))


def geometry_features(vectors: torch.Tensor) -> torch.Tensor:
    """[v ; d] with d = sqrt(|v|^2 + 1e-15)."""
    d = torch.sqrt(vectors.square().sum(-1) + 1e-15)
    return torch.cat((vectors, d[:, None]), dim=-1)


class RMSNorm(nn.Module):
    """g * x / sqrt(mean(x^2) + eps), eps = float32 machine epsilon, no bias."""

    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        eps = torch.finfo(x.dtype).eps
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * self.weight


class GatedFFN(nn.Module):
    """W_out [a * sigmoid(b)] + b_out, [a ; b] = halves of W_in x + b_in."""

    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.inp = nn.Linear(width, 2 * hidden)
        self.out = nn.Linear(hidden, width)

    def forward(self, x):
        a, b = self.inp(x).chunk(2, dim=-1)
        return self.out(a * torch.sigmoid(b))


class TwoLayer(nn.Module):
    """Lin2(silu(Lin1(x)))."""

    def __init__(self, width_in: int, hidden: int, width_out: int):
        super().__init__()
        self.lin1 = nn.Linear(width_in, hidden)
        self.lin2 = nn.Linear(hidden, width_out)

    def forward(self, x):
        return self.lin2(F.silu(self.lin1(x)))


class Grouping:
    """every atom a owns one row; slot 0 is the centre token, slots 1.. its edges.

    Built from topology only (no gradient). Every edge appears exactly once.
    """

    def __init__(self, centre: torch.Tensor, n_atoms: int):
        degree = torch.bincount(centre, minlength=n_atoms)
        self.width = 1 + int(degree.max()) if centre.numel() else 1
        order = torch.argsort(centre, stable=True)
        start = torch.cumsum(degree, 0) - degree
        slot = torch.empty_like(centre)
        slot[order] = torch.arange(centre.numel(), device=centre.device) - start[centre[order]] + 1
        self.row, self.slot, self.n_atoms = centre, slot, n_atoms

    def scatter(self, centre_tokens, edge_tokens):
        out = centre_tokens.new_zeros((self.n_atoms, self.width, centre_tokens.shape[-1]))
        out[:, 0] = centre_tokens
        out[self.row, self.slot] = edge_tokens
        return out

    def weights(self, c):
        w = c.new_zeros((self.n_atoms, self.width))
        w[:, 0] = 1.0
        w[self.row, self.slot] = c
        return w


class LocalAttention(nn.Module):
    """weighted multi-head self-attention inside every group, no inner residual."""

    def __init__(self):
        super().__init__()
        self.down = nn.Linear(D_NODE, D_EDGE)
        self.up = nn.Linear(D_EDGE, D_NODE)
        self.norm = RMSNorm(D_EDGE)
        self.qkv = nn.Linear(D_EDGE, 3 * D_EDGE)
        self.proj = nn.Linear(D_EDGE, D_EDGE)

    def forward(self, z, e, group: Grouping, log_w):
        tokens = self.norm(group.scatter(self.down(z), e))
        n, k, _ = tokens.shape
        q, key, val = self.qkv(tokens).reshape(n, k, 3, HEADS, D_EDGE // HEADS).permute(2, 0, 3, 1, 4)
        scores = q @ key.transpose(-1, -2) * (D_EDGE // HEADS) ** -0.5
        prob = (scores + log_w[:, None, None, :]).softmax(dim=-1)
        delta = self.proj((prob @ val).transpose(1, 2).reshape(n, k, D_EDGE))
        return z + self.up(delta[:, 0]), e + delta[group.row, group.slot]


class Block(nn.Module):
    """Block i: [edge re-encoding] -> attention grouped by sender (even i) or receiver (odd i) -> feed-forward -> [reverse-edge mixing]."""

    def __init__(self, index: int):
        super().__init__()
        self.index = index
        self.grouping = "S" if index % 2 == 0 else "D"
        self.last = index == N_BLOCKS - 1
        if index > 0:
            self.re_geom = nn.Linear(4, D_EDGE)
            self.re_species = nn.Embedding(N_SPECIES, D_EDGE)
            self.re_mix = TwoLayer(3 * D_EDGE, D_EDGE, D_EDGE)
        self.attn = LocalAttention()
        self.node_norm = RMSNorm(D_NODE)
        self.node_ffn = GatedFFN(D_NODE, 2 * D_NODE)
        if not self.last:  # the final edge state does not reach the energy
            self.edge_norm = RMSNorm(D_EDGE)
            self.edge_ffn = GatedFFN(D_EDGE, 2 * D_EDGE)
            self.rev_norm = nn.LayerNorm(2 * D_EDGE, eps=1e-5)
            self.rev_mix = TwoLayer(2 * D_EDGE, 2 * D_EDGE, D_EDGE)

    def forward(self, z, m, ctx):
        baseline = m
        if self.index > 0:
            e = self.re_mix(torch.cat((self.re_geom(ctx["geom"]), self.re_species(ctx["z_receiver"]), m), -1))
        else:
            e = m
        z, e = self.attn(z, e, ctx[self.grouping], ctx["log_w_" + self.grouping])
        z = z + self.node_ffn(self.node_norm(z))
        if self.last:
            return z, None
        e = e + self.edge_ffn(self.edge_norm(e))
        e = e * ctx["inside"]
        opposite = e[ctx["reverse"]] * ctx["reverse_valid"]
        return z, baseline + e + self.rev_mix(self.rev_norm(torch.cat((e, opposite), -1)))


class FSModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.node_species = nn.Embedding(N_SPECIES, D_LATENT)
        self.edge_species = nn.Embedding(N_SPECIES, D_LATENT)
        self.edge_geom = nn.Linear(4, D_LATENT)
        self.edge_mix = TwoLayer(2 * D_LATENT, D_LATENT, D_LATENT)
        self.node_up = nn.Linear(D_LATENT, D_NODE)
        self.edge_up = nn.Linear(D_LATENT, D_EDGE)
        self.node_down = nn.Linear(D_NODE, D_LATENT)
        self.blocks = nn.ModuleList(Block(i) for i in range(N_BLOCKS))
        self.readout = TwoLayer(D_LATENT, 128, 1)
        self.register_buffer("energy_var", torch.ones(1))
        self.register_buffer("energy_mean", torch.zeros(1))
        self.register_buffer("reference", torch.zeros(118))

    @staticmethod
    def topology(senders, receivers, shifts, n_atoms):
        """Topology-only context: both groupings and the reverse-edge lookup."""
        ctx = {"S": Grouping(senders, n_atoms), "D": Grouping(receivers, n_atoms)}
        key = torch.cat((senders[:, None], receivers[:, None], shifts), 1)
        want = torch.cat((receivers[:, None], senders[:, None], -shifts), 1)
        uniq, inv = torch.unique(torch.cat((key, want)), dim=0, return_inverse=True)
        lookup = torch.full((uniq.shape[0],), -1, dtype=torch.long, device=senders.device)
        lookup[inv[: len(senders)]] = torch.arange(len(senders), device=senders.device)
        rev = lookup[inv[len(senders):]]
        ctx["reverse"], ctx["reverse_valid_bool"] = rev.clamp_min(0), rev >= 0
        return ctx

    def forward(self, numbers, vectors, senders, receivers, graph_index, n_graphs, ctx):
        geom = geometry_features(vectors)
        c = cutoff_weight(torch.linalg.vector_norm(vectors, dim=-1))
        ctx = dict(ctx, geom=geom, z_receiver=numbers[receivers],
                   inside=(c > 0).to(vectors.dtype)[:, None],
                   reverse_valid=ctx["reverse_valid_bool"].to(vectors.dtype)[:, None])
        for g in ("S", "D"):
            w = ctx[g].weights(c)
            ctx["log_w_" + g] = torch.where(w > 0, w, torch.ones_like(w)).log().masked_fill(w <= 0, float("-inf"))
        e0 = self.edge_mix(torch.cat((self.edge_geom(geom), self.edge_species(numbers[receivers])), -1))
        z, m = self.node_up(self.node_species(numbers)), self.edge_up(e0)
        for block in self.blocks:
            z, m = block(z, m, ctx)
        mu = self.readout(self.node_down(z))[:, 0]
        atomic = mu * self.energy_var[0].sqrt() + self.energy_mean[0] + self.reference[numbers]
        return atomic.new_zeros(n_graphs).index_add(0, graph_index, atomic)
