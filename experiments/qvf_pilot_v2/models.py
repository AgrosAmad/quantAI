"""Pilot v2 models: the pilot v1 architectures, unchanged except for dtype-safe constants and
initialisation through the named 'init' stream (see protocol.py).

  quantum                        Project Z spatial head: 5 spatial slots on 5 data wires + 2 work wires,
                                 7 qubits, star CRY block, read-out Z0+Z3, Z1+Z4, Z2
  no_entanglement                identical, CRY gates removed (product state)
  classical_twin                 identical front end; circuit replaced by an 8-wide LeakyReLU MLP on the
                                 cos/sin of the same 25 angles (pilot v1 'classical_twin_fixed')
  superposition                  5 content + 3 address qubits, 3x3 window, coherent branch mixing
  superposition_no_interference  same branches, no mixing; 14-parameter classical softmax over branch colours
  superposition_dephased         same circuit and parameters as superposition; address dephased around mixing

Models with the same parameter shapes start from identical values for a given seed:
quantum == no_entanglement; classical_twin shares the whole front end with quantum;
superposition == superposition_dephased; superposition_no_interference shares all but its fusion head.
"""
import math

import torch
from torch import nn

from .protocol import stream_seed

MODELS = ('quantum', 'no_entanglement', 'classical_twin',
          'superposition', 'superposition_no_interference', 'superposition_dephased')
QUBITS = {'quantum': 7, 'no_entanglement': 7, 'classical_twin': 0, 'superposition': 8,
          'superposition_no_interference': 8, 'superposition_dephased': 8}
TWIN_WIDTH = 8
OFFSETS = ((0., -1.), (-1., 0.), (0., 0.), (1., 0.), (0., 1.))            # left, above, centre, below, right
NEIGHBOURS = ((-1., -1.), (-1., 0.), (-1., 1.), (0., -1.), (0., 1.), (1., -1.), (1., 0.), (1., 1.))
CTRL = (0, 2, 4)


# ------------------------------------------------------------------ simulator pieces
def ry(state, theta, wire):
    axis = wire + 1
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    if theta.dim() == 1:
        shape = (-1,) + (1,) * (state.dim() - 2)
        c, s = c.reshape(shape), s.reshape(shape)
    a0, a1 = state.unbind(axis)
    return torch.stack((c * a0 - s * a1, s * a0 + c * a1), axis)


def cry(state, theta, control, target):
    s0, s1 = state.unbind(control + 1)
    t = target if target < control else target - 1
    return torch.stack((s0, ry(s1, theta, t)), control + 1)


def ry_branch(state, theta, wire):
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
    v = ry_mat(theta[..., 0])
    for w in range(1, 5):
        r = ry_mat(theta[..., w])
        v = torch.einsum('...ab,...cd->...acbd', v, r).reshape(*theta.shape[:-1], v.shape[-2] * 2, v.shape[-1] * 2)
    return v


def positional_encoding(coords, freqs=6):
    bands = 2. ** torch.arange(freqs, device=coords.device, dtype=coords.dtype)
    x = coords[..., None] * bands
    return torch.cat((coords, torch.sin(x).flatten(-2), torch.cos(x).flatten(-2)), -1)


def read_grid(grid, coords):
    B, C, H, W = grid.shape
    y = coords[:, 0].clamp(0, 1) * (H - 1); x = coords[:, 1].clamp(0, 1) * (W - 1)
    y0, x0 = y.floor().long(), x.floor().long()
    y1, x1 = (y0 + 1).clamp(max=H - 1), (x0 + 1).clamp(max=W - 1)
    dy, dx = y - y0, x - x0
    flat = grid.flatten(2)
    out = 0
    for yy, xx, w in ((y0, x0, (1 - dy) * (1 - dx)), (y0, x1, (1 - dy) * dx), (y1, x0, dy * (1 - dx)), (y1, x1, dy * dx)):
        out = out + flat[:, :, yy * W + xx] * w
    return out.transpose(1, 2)


def mlp(inp, hidden, out, layers=3, act=nn.ReLU):
    dims = [inp] + [hidden] * layers
    mods = []
    for a, b in zip(dims[:-1], dims[1:]):
        mods += [nn.Linear(a, b), act()]
    return nn.Sequential(*mods, nn.Linear(hidden, out))


def _features(model, codes, coords, n_spots):
    B, Q = len(codes), len(coords)
    feats, start = [], 0
    for k, size in enumerate(model.grid_sizes):
        grid = codes[:, start:start + 4 * size * size].reshape(B, 4, size, size)
        start += 4 * size * size
        spots = coords[:, None] + model.offsets[None] / (size - 1)
        feats.append(model.values[k](read_grid(grid, spots.reshape(-1, 2)).reshape(B, Q, n_spots, 4)))
    feats = torch.cat(feats, -1)
    pos = positional_encoding(coords, model.freqs)[None, :, None].expand(B, -1, n_spots, -1)
    role = model.offsets[None, None].expand(B, Q, -1, -1)
    return math.pi * torch.tanh(model.encoder(torch.cat((feats, pos, role), -1)))


# ------------------------------------------------------------------ 7-qubit spatial head and its controls
class Painter(nn.Module):
    def __init__(self, mode, grid_sizes=(2, 4, 8), freqs=6, width=128, qubits=7, rounds=5):
        super().__init__()
        assert mode in ('quantum', 'no_entanglement', 'classical_twin')
        self.mode, self.grid_sizes, self.freqs, self.n, self.rounds = mode, grid_sizes, freqs, qubits, rounds
        self.code_size = 4 * sum(s * s for s in grid_sizes)
        self.values = nn.ModuleList(nn.Linear(4, 4) for _ in grid_sizes)
        self.encoder = mlp(12 + 2 + 4 * freqs + 2, width, rounds)
        nn.init.normal_(self.encoder[-1].weight, std=0.01); nn.init.zeros_(self.encoder[-1].bias)
        self.register_buffer('offsets', torch.tensor(OFFSETS))
        if mode == 'classical_twin':
            self.head = mlp(2 * 5 * rounds, TWIN_WIDTH, 3, layers=2, act=nn.LeakyReLU)
        else:
            self.pairs = [(2, i) for i in range(qubits) if i != 2]
            self.filters = nn.Parameter(0.1 * torch.randn(rounds, 4))
            self.weights = nn.Parameter(0.1 * torch.randn(qubits, rounds))
            k = torch.arange(2 ** qubits)[:, None]
            self.register_buffer('signs', 1. - 2. * ((k >> torch.arange(qubits - 1, -1, -1)) & 1).float())

    def angles(self, codes, coords):
        a = _features(self, codes, coords, 5)                                   # (B, Q, 5 spots, 5 rounds)
        return a.reshape(len(codes) * len(coords), 5, self.rounds).transpose(1, 2)  # (N, round, wire)

    def block(self, r):
        d = 2 ** self.n
        st = torch.eye(d, device=self.filters.device, dtype=self.filters.dtype).reshape(d, *[2] * self.n)
        f = self.filters[r]
        for a, b in self.pairs:
            st = ry(st, f[0], a); st = ry(st, f[1], b)
            if self.mode == 'quantum':
                st = cry(st, f[2], a, b); st = cry(st, f[3], b, a)
        for q in range(self.n):
            st = ry(st, self.weights[q, r], q)
        return st.reshape(d, d)

    def forward(self, codes, coords):
        B, Q = len(codes), len(coords)
        a = self.angles(codes, coords)
        if self.mode == 'classical_twin':
            return self.head(torch.cat((torch.cos(a), torch.sin(a)), -1).flatten(1)).reshape(B, Q, 3)
        N = len(a)
        state = torch.zeros(N, 2 ** self.n, device=a.device, dtype=a.dtype); state[:, 0] = 1.
        state = state.reshape(N, *[2] * self.n)
        half_pi = torch.tensor(math.pi / 2, device=a.device, dtype=a.dtype)
        for w in range(5):
            state = ry(state, half_pi, w)
        for r in range(self.rounds):
            for w in range(5):
                state = ry(state, a[:, r, w], w)
            state = (state.reshape(N, -1) @ self.block(r)).reshape(N, *[2] * self.n)
        z = state.reshape(N, -1).square() @ self.signs.to(a.dtype)
        return torch.stack((z[:, 0] + z[:, 3], z[:, 1] + z[:, 4], z[:, 2]), -1).reshape(B, Q, 3)


# ------------------------------------------------------------------ 8-qubit neighbour superposition and its controls
class SuperPainter(nn.Module):
    def __init__(self, mode, grid_sizes=(2, 4, 8), freqs=6, width=128, rounds=5):
        super().__init__()
        assert mode in ('superposition', 'superposition_no_interference', 'superposition_dephased')
        self.mode, self.grid_sizes, self.freqs, self.rounds = mode, grid_sizes, freqs, rounds
        self.code_size = 4 * sum(s * s for s in grid_sizes)
        self.values = nn.ModuleList(nn.Linear(4, 4) for _ in grid_sizes)
        self.encoder = mlp(12 + 2 + 4 * freqs + 2, width, rounds * 5)
        nn.init.normal_(self.encoder[-1].weight, std=0.01); nn.init.zeros_(self.encoder[-1].bias)
        self.register_buffer('offsets', torch.tensor(((0., 0.),) + NEIGHBOURS))
        self.pairs = [(2, i) for i in range(5) if i != 2]
        self.filters = nn.Parameter(0.1 * torch.randn(rounds, 4))
        self.weights = nn.Parameter(0.1 * torch.randn(5, rounds))
        k = torch.arange(32)[:, None]
        self.register_buffer('signs', 1. - 2. * ((k >> torch.arange(4, -1, -1)) & 1).float())
        if mode in ('superposition', 'superposition_dephased'):
            self.alpha = nn.Parameter(0.1 * torch.randn(rounds - 1, 3))
            self.beta = nn.Parameter(0.1 * torch.randn(rounds - 1, 3))
        else:
            self.attn = nn.Linear(5, 1)
            self.branch_bias = nn.Parameter(torch.zeros(8))

    def angles(self, codes, coords):
        a = _features(self, codes, coords, 9)                                   # (B, Q, 9, 25)
        return a.reshape(len(codes) * len(coords), 9, self.rounds, 5)          # (N, spot, round, wire)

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

    def coherent_or_unmixed_probs(self, centre, nbr):
        N = len(centre)
        start = 1 / 16. if self.mode == 'superposition' else 1 / math.sqrt(32)
        state = torch.full((N, 8, 32), start, device=centre.device, dtype=centre.dtype).reshape(N, 8, *[2] * 5)
        for r in range(self.rounds):
            for w in range(5):
                state = ry(state, centre[:, r, w], 1 + w)
                state = ry_branch(state, nbr[:, :, r, w], w)
            state = (state.reshape(N * 8, 32) @ self.block(r)).reshape(N, 8, *[2] * 5)
            if self.mode == 'superposition' and r < self.rounds - 1:
                full = state.reshape(N, *[2] * 8)
                for j in range(3):
                    full = ry(full, self.alpha[r, j], j)
                    full = cry(full, self.beta[r, j], 3 + CTRL[j], j)
                state = full.reshape(N, 8, *[2] * 5)
        return state.reshape(N, 8, 32).square()

    def dephased_probs(self, centre, nbr):
        N = len(centre)
        theta = centre[:, None] + nbr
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
        return torch.diagonal(rho, dim1=-2, dim2=-1)                             # (N, 8, 32)

    def forward(self, codes, coords):
        B, Q = len(codes), len(coords)
        a = self.angles(codes, coords)
        centre, nbr = a[:, 0], a[:, 1:]
        signs = self.signs.to(a.dtype)
        if self.mode == 'superposition_no_interference':
            z = self.coherent_or_unmixed_probs(centre, nbr) @ signs               # (N, 8, 5)
            rgb_k = torch.stack((z[..., 0] + z[..., 3], z[..., 1] + z[..., 4], z[..., 2]), -1)
            w8 = torch.softmax(self.attn(z).squeeze(-1) + self.branch_bias, -1)
            rgb = (w8[..., None] * rgb_k).sum(1)
        else:
            probs = self.dephased_probs(centre, nbr) if self.mode == 'superposition_dephased' \
                else self.coherent_or_unmixed_probs(centre, nbr)
            z = probs.sum(1) @ signs
            rgb = torch.stack((z[:, 0] + z[:, 3], z[:, 1] + z[:, 4], z[:, 2]), -1)
        return rgb.reshape(B, Q, 3)


def build(name, seed):
    """Initialise from the (seed, 'init') stream only; the global RNG outside is untouched."""
    if name not in MODELS:
        raise ValueError(name)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(stream_seed(seed, 'init'))     # CPU generator only
        return SuperPainter(name) if name.startswith('superposition') else Painter(name)


def summary(model, name):
    total = sum(p.numel() for p in model.parameters())
    special = sum(p.numel() for n, p in model.named_parameters()
                  if n in ('filters', 'weights', 'alpha', 'beta', 'branch_bias') or n.startswith(('head', 'attn')))
    if name == 'no_entanglement':
        special -= model.filters[:, 2:].numel()          # the CRY angles exist but are never used
    return {'qubits': QUBITS[name], 'total_parameters': total, 'circuit_or_head_parameters': special,
            'code_values_per_image': model.code_size}
