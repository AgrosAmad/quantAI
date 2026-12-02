"""Neighbour superposition field (8 qubits = 5 content + 3 address) and its controls.

Same notes grids and slot MLP style as Project Z. For a queried pixel, the centre spot and its 8
neighbours (3x3 window, one grid cell apart at each of the three scales) are read. Each round:
  1. RY(centre angles) on the 5 content wires, in every branch;
  2. RY(neighbour-k angles) on the content wires inside address branch k (uniformly controlled RY);
  3. the Project Z star block on the content register (shared filters, centre wire 2);
  4. between rounds, RY on each address qubit and CRY on it controlled by a content wire.
Read-out traces out the address and uses Z0+Z3, Z1+Z4, Z2. The dephased control removes all
coherence between address values before and after every mixing step (exact density-matrix
simulation, one 32x32 block per address value). The circuits were checked against explicit
256x256 simulations in tests.py (and, NumPy-only, ../qvf_pilot_superposition/verify_circuits_numpy.py
on the eldana/z9-quantum-check branch).
"""
import math

import torch
from torch import nn

from experiments.qvf_repro.qvf_fast import MLPEmbedding, positional_embedding
from experiments.qvf_project_z.hires_models import sparse_bilinear

NEIGHBOURS = ((-1., -1.), (-1., 0.), (-1., 1.), (0., -1.), (0., 1.), (1., -1.), (1., 0.), (1., 1.))
CTRL = (0, 2, 4)


def ry(state, theta, wire):
    axis = wire + 1
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    if theta.dim() == 1:
        shape = (-1,) + (1,) * (state.dim() - 2)
        c, s = c.view(shape), s.view(shape)
    a0, a1 = state.unbind(axis)
    return torch.stack((c * a0 - s * a1, s * a0 + c * a1), axis)


def cry(state, theta, control, target):
    s0, s1 = state.unbind(control + 1)
    t = target if target < control else target - 1
    return torch.stack((s0, ry(s1, theta, t)), control + 1)


def ry_branch(state, theta, wire):
    """state (N, 8, 2,2,2,2,2); theta (N, 8): a different angle in every address branch."""
    axis = 2 + wire
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    shape = tuple(theta.shape) + (1,) * (state.dim() - 3)
    c, s = c.reshape(shape), s.reshape(shape)
    a0, a1 = state.unbind(axis)
    return torch.stack((c * a0 - s * a1, s * a0 + c * a1), axis)


def ry_mat(theta):
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    return torch.stack((torch.stack((c, -s), -1), torch.stack((s, c), -1)), -2)


def upload_unitary(theta):
    """theta (..., 5) -> (..., 32, 32) = RY_0 (x) ... (x) RY_4, wire 0 most significant."""
    v = ry_mat(theta[..., 0])
    for w in range(1, 5):
        r = ry_mat(theta[..., w])
        v = torch.einsum('...ab,...cd->...acbd', v, r).reshape(*theta.shape[:-1], v.shape[-2] * 2, v.shape[-1] * 2)
    return v


class SuperField(nn.Module):
    def __init__(self, mode, seed, grid_sizes=(2, 4, 8), frequencies=6, width=128, rounds=5):
        super().__init__()
        if mode not in ('superposition', 'superposition_dephased'):
            raise ValueError(mode)
        self.mode, self.grid_sizes, self.frequencies, self.rounds = mode, tuple(grid_sizes), frequencies, rounds
        self.code_size = 4 * sum(s * s for s in self.grid_sizes)
        g = torch.Generator().manual_seed(seed + 9001)     # identical initial values for both modes
        self.values = nn.ModuleList(nn.Linear(4, 4) for _ in self.grid_sizes)
        pos_width = 2 + 4 * frequencies
        self.encoder = MLPEmbedding(12 + pos_width + 2, width, rounds * 5, 3, amplitude_output=False)
        for m in list(self.values) + list(self.encoder.layers):
            bound = 1 / math.sqrt(m.in_features)
            with torch.no_grad():
                m.weight.copy_(torch.rand(m.weight.shape, generator=g) * 2 * bound - bound)
                m.bias.copy_(torch.rand(m.bias.shape, generator=g) * 2 * bound - bound)
        with torch.no_grad():
            last = self.encoder.layers[-1]
            last.weight.copy_(torch.randn(last.weight.shape, generator=g) * 0.01)
            last.bias.zero_()
        self.filters = nn.Parameter(torch.randn(rounds, 4, generator=g) * 0.1)
        self.weights = nn.Parameter(torch.randn(5, rounds, generator=g) * 0.1)
        self.alpha = nn.Parameter(torch.randn(rounds - 1, 3, generator=g) * 0.1)
        self.beta = nn.Parameter(torch.randn(rounds - 1, 3, generator=g) * 0.1)
        self.register_buffer('offsets', torch.tensor(((0., 0.),) + NEIGHBOURS), persistent=False)
        k = torch.arange(32)[:, None]
        self.register_buffer('signs', 1. - 2. * ((k >> torch.arange(4, -1, -1)) & 1).float(), persistent=False)
        self.pairs = [(2, i) for i in range(5) if i != 2]

    # ---------------------------------------------------------------- classical front end
    def angles(self, codes, coords):
        B, Q = len(codes), len(coords)
        feats, start = [], 0
        for k, size in enumerate(self.grid_sizes):
            n = 4 * size * size
            grid = codes[:, start:start + n].reshape(B, 4, size, size)
            start += n
            spots = coords[:, None] + self.offsets[None].to(coords.dtype) / (size - 1)
            raw = sparse_bilinear(grid, spots.reshape(-1, 2)).reshape(B, Q, 9, 4)
            feats.append(self.values[k](raw))
        feats = torch.cat(feats, -1)
        pos = positional_embedding(coords, self.frequencies)[None, :, None].expand(B, -1, 9, -1)
        role = self.offsets.to(codes.dtype)[None, None].expand(B, Q, -1, -1)
        a = math.pi * torch.tanh(self.encoder(torch.cat((feats, pos, role), -1)))
        return a.reshape(B * Q, 9, self.rounds, 5)                       # (N, spot, round, wire)

    # ---------------------------------------------------------------- circuit pieces
    def block(self, r):
        st = torch.eye(32, device=self.filters.device, dtype=self.filters.dtype).reshape(32, *[2] * 5)
        f = self.filters[r]
        for a, b in self.pairs:
            st = ry(st, f[0], a); st = ry(st, f[1], b)
            st = cry(st, f[2], a, b); st = cry(st, f[3], b, a)
        for q in range(5):
            st = ry(st, self.weights[q, r], q)
        return st.reshape(32, 32)

    def mix_matrix(self, r):
        st = torch.eye(256, device=self.alpha.device, dtype=self.alpha.dtype).reshape(256, *[2] * 8)
        for j in range(3):
            st = ry(st, self.alpha[r, j], j)
            st = cry(st, self.beta[r, j], 3 + CTRL[j], j)
        return st.reshape(256, 256)

    def coherent_probs(self, centre, nbr):
        N = len(centre)
        state = torch.full((N, 8, 32), 1 / 16., device=centre.device, dtype=centre.dtype).reshape(N, 8, *[2] * 5)
        for r in range(self.rounds):
            for w in range(5):
                state = ry(state, centre[:, r, w], 1 + w)
                state = ry_branch(state, nbr[:, :, r, w], w)
            state = (state.reshape(N * 8, 32) @ self.block(r)).reshape(N, 8, *[2] * 5)
            if r < self.rounds - 1:
                full = state.reshape(N, *[2] * 8)
                for j in range(3):
                    full = ry(full, self.alpha[r, j], j)
                    full = cry(full, self.beta[r, j], 3 + CTRL[j], j)
                state = full.reshape(N, 8, *[2] * 5)
        return state.reshape(N, 256).square()

    def dephased_probs(self, centre, nbr):
        N = len(centre)
        theta = centre[:, None] + nbr                                     # RY(a)RY(b) = RY(a+b) on a wire
        rho = torch.full((N, 8, 32, 32), 1 / 256., device=centre.device, dtype=centre.dtype)
        for r in range(self.rounds):
            v = upload_unitary(theta[:, :, r])
            rho = v @ rho @ v.transpose(-1, -2)
            mb = self.block(r)
            rho = mb.T @ rho @ mb
            if r < self.rounds - 1:
                A = self.mix_matrix(r).T.reshape(8, 32, 8, 32)
                new = 0
                for k in range(8):
                    ak = A[:, :, k, :]
                    x = torch.einsum('jab,nbc->njac', ak, rho[:, k])
                    new = new + torch.einsum('njac,jdc->njad', x, ak)
                rho = new
        return torch.diagonal(rho, dim1=-2, dim2=-1).reshape(N, 256)

    # ---------------------------------------------------------------- interface
    def probabilities(self, codes, coords):
        a = self.angles(codes, coords)
        centre, nbr = a[:, 0], a[:, 1:]
        return self.coherent_probs(centre, nbr) if self.mode == 'superposition' else self.dephased_probs(centre, nbr)

    def readout(self, probs):
        z = probs.reshape(-1, 8, 32).sum(1) @ self.signs.to(probs.dtype)
        return torch.stack((z[:, 0] + z[:, 3], z[:, 1] + z[:, 4], z[:, 2]), -1)

    def forward(self, codes, coords):
        return self.readout(self.probabilities(codes, coords)).reshape(len(codes), len(coords), 3)

    def quantum_parameters(self):
        return [self.filters, self.weights, self.alpha, self.beta]
