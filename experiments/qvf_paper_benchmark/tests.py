"""Tests to run on the server BEFORE any real experiment (CPU is enough, ~minutes):

  python -m experiments.qvf_paper_benchmark.tests

1. Superposition circuits (coherent and dephased) against explicit 256x256 simulations (float64).
2. The dephased model equals the coherent one when address mixing is off, and differs when on.
3. The QVF wrapper reproduces the audited qvf_repro QVFImage exactly.
4. The 3D spatial circuit read-out against an explicit simulation.
5. Signed distances of a cube against the analytic SDF (PyTorch path of geometry.py).
6. Every model: output shape, finite values, gradients reach the codes.
"""
import math

import numpy as np
import torch

from experiments.qvf_repro.qvf_fast import positional_embedding
from . import models as M
from . import sdf_study as S
from . import geometry as G
from .superposition import SuperField, CTRL

torch.set_default_dtype(torch.float64)
FAILED = []


def check(name, ok, info=''):
    print(f'{name:66s} {info:24s} {"OK" if ok else "FAIL"}')
    if not ok:
        FAILED.append(name)


def kron_ops(n):
    I = torch.eye(2)
    def RY(t): c, s = math.cos(t / 2), math.sin(t / 2); return torch.tensor([[c, -s], [s, c]])
    def op1(U, q):
        m = torch.ones(1, 1)
        for k in range(n): m = torch.kron(m, U if k == q else I)
        return m
    def ctrl(U, c, t):
        P0, P1 = torch.diag(torch.tensor([1., 0.])), torch.diag(torch.tensor([0., 1.]))
        A = torch.ones(1, 1); B = torch.ones(1, 1)
        for k in range(n):
            A = torch.kron(A, P0 if k == c else I); B = torch.kron(B, P1 if k == c else (U if k == t else I))
        return A + B
    return RY, op1, ctrl


def explicit_superposition(model, centre, nbr, dephase):
    RY, op1, ctrl = kron_ops(8)
    P = lambda k: torch.kron(torch.diag(torch.eye(8)[k]), torch.eye(32))
    def deph(rho):
        out = torch.zeros_like(rho)
        for k in range(8):
            s = slice(32 * k, 32 * k + 32); out[s, s] = rho[s, s]
        return out
    psi = torch.full((256,), 1 / 16.)
    rho = deph(torch.outer(psi, psi))
    f, w, al, be = (x.detach() for x in (model.filters, model.weights, model.alpha, model.beta))
    for r in range(model.rounds):
        Us = []
        for q in range(5):
            Us.append(op1(RY(float(centre[r, q])), 3 + q))
            Us.append(sum(P(k) @ op1(RY(float(nbr[k, r, q])), 3 + q) for k in range(8)))
        for a, b in model.pairs:
            Us += [op1(RY(float(f[r, 0])), 3 + a), op1(RY(float(f[r, 1])), 3 + b),
                   ctrl(RY(float(f[r, 2])), 3 + a, 3 + b), ctrl(RY(float(f[r, 3])), 3 + b, 3 + a)]
        Us += [op1(RY(float(w[q, r])), 3 + q) for q in range(5)]
        mix = []
        if r < model.rounds - 1:
            for j in range(3):
                mix += [op1(RY(float(al[r, j])), j), ctrl(RY(float(be[r, j])), 3 + CTRL[j], j)]
        for U in Us + mix:
            psi = U @ psi
        for U in Us:
            rho = U @ rho @ U.T
        if mix:
            for U in mix:
                rho = U @ rho @ U.T
            rho = deph(rho)
    return torch.diagonal(rho) if dephase else psi.square()


def test_superposition():
    torch.manual_seed(0)
    for mode in ('superposition', 'superposition_dephased'):
        m = SuperField(mode, seed=0)
        with torch.no_grad():
            m.alpha.normal_(0, 1); m.beta.normal_(0, 1); m.filters.normal_(0, 1); m.weights.normal_(0, 1)
        centre, nbr = torch.randn(2, 5, 5), torch.randn(2, 8, 5, 5)
        fast = m.coherent_probs(centre, nbr) if mode == 'superposition' else m.dephased_probs(centre, nbr)
        err = max((fast[i] - explicit_superposition(m, centre[i], nbr[i], mode != 'superposition')).abs().max().item() for i in range(2))
        check(f'{mode}: fast vs explicit 256x256 simulation', err < 1e-10, f'max diff {err:.1e}')
    a, b = SuperField('superposition', 0), SuperField('superposition_dephased', 0)
    check('coherent and dephased models start from identical parameters',
          all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values())))
    codes, coords = torch.randn(2, a.code_size), torch.rand(7, 2)
    with torch.no_grad():
        a.alpha.normal_(0, 1); a.beta.normal_(0, 1)
        a.encoder.layers[-1].weight.normal_(0, 1)          # make neighbour branches differ clearly
        b.load_state_dict(a.state_dict())
        d_mix = (a(codes, coords) - b(codes, coords)).abs().max().item()
        for m in (a, b): m.alpha.zero_(); m.beta.zero_()
        d0 = (a(codes, coords) - b(codes, coords)).abs().max().item()
    check('no mixing: coherent == dephased', d0 < 1e-12, f'{d0:.1e}')
    check('with mixing: coherent != dephased (interference present)', d_mix > 1e-4, f'{d_mix:.1e}')


def test_vanilla_wrapper():
    from experiments.qvf_repro.qvf_fast import QVFImage
    m = M.build('qvf', 0)
    ref = QVFImage(m.cfg_dict); ref.load_state_dict(m.field.state_dict())
    codes, coords = torch.randn(3, 64), torch.rand(11, 2)
    pos = positional_embedding(coords, m.cfg_dict['L_embed'])
    x = torch.cat((codes[:, None].expand(-1, 11, -1), pos[None].expand(3, -1, -1)), -1).flatten(0, 1)
    err = (m(codes, coords).reshape(-1, 3) - ref(x)).abs().max().item()
    check('qvf wrapper == audited QVFImage', err < 1e-12, f'{err:.1e}')
    err = (m.readout(m.probabilities(codes, coords)) - m(codes, coords).reshape(-1, 3)).abs().max().item()
    check('qvf probabilities/read-out == forward (used for shots)', err < 1e-10, f'{err:.1e}')


def test_no_entanglement():
    torch.set_default_dtype(torch.float32)
    a, b = M.build('spatial', 0), M.build('spatial_no_entanglement', 0)
    check('spatial and spatial_no_entanglement start from identical parameters',
          all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values())))
    with torch.no_grad():
        for m in (a, b):
            m.net.heads[0].filters.normal_(0, 1, generator=torch.Generator().manual_seed(3))
    h_no, h = b.net.heads[0], a.net.heads[0]
    with torch.no_grad():
        saved = h.filters.clone(); h.filters[:, 0, 2:] = 0          # CRY(0) = identity
        same = all(torch.allclose(h.block_matrix(i), h_no.block_matrix(i), atol=1e-6) for i in range(5))
        h.filters.copy_(saved)
        codes, coords = torch.randn(2, a.code_size), torch.rand(9, 2)
        differ = (a(codes, coords) - b(codes, coords)).abs().max().item()
    check('no-entanglement block == full block with CRY angles set to 0', same)
    check('no-entanglement model output differs from the entangled one', differ > 1e-5, f'{differ:.1e}')
    torch.set_default_dtype(torch.float64)


def test_sdf_circuit():
    m = S.SpatialSDF(seed=0)
    with torch.no_grad():
        m.filters.normal_(0, 1); m.weights.normal_(0, 1)
    RY, op1, ctrl = kron_ops(7)
    a = torch.randn(7, 5)
    psi = torch.full((128,), 1 / math.sqrt(128))
    for r in range(5):
        for q in range(7): psi = op1(RY(float(a[q, r])), q) @ psi
        f = m.filters[r].detach()
        for x, y in m.pairs:
            psi = op1(RY(float(f[0])), x) @ psi; psi = op1(RY(float(f[1])), y) @ psi
            psi = ctrl(RY(float(f[2])), x, y) @ psi; psi = ctrl(RY(float(f[3])), y, x) @ psi
        for q in range(7): psi = op1(RY(float(m.weights[q, r])), q) @ psi
    ref = (psi.reshape(2, 64).square().sum(-1) * torch.tensor([1., -1.])).sum()
    state = torch.full((1, 128), 1 / math.sqrt(128)).reshape(1, *[2] * 7)
    from .superposition import ry
    for r in range(5):
        for q in range(7): state = ry(state, a[q, r:r + 1], q)
        state = (state.reshape(1, 128) @ m.block(r)).reshape(1, *[2] * 7)
    p = state.reshape(2, 64).square().sum(-1)
    err = abs(float(p[0] - p[1] - ref))
    check('3D spatial circuit: fast vs explicit', err < 1e-10, f'{err:.1e}')


def test_geometry_torch():
    V = torch.tensor([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    F = torch.tensor([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
    q = torch.rand(2000, 3) * 2 - 1
    d = (q.abs() - 0.5)
    exact = d.clamp_min(0).norm(dim=1) + d.max(1).values.clamp_max(0)
    err = (G.signed_distance(q, V, F, torch, point_chunk=500, face_chunk=5) - exact).abs().max().item()
    check('signed distance (torch path) on a cube', err < 1e-9, f'{err:.1e}')


def test_all_models():
    torch.set_default_dtype(torch.float32)
    for name in M.NAMES:
        m = M.build(name, 0)
        codes = torch.nn.Parameter(torch.randn(2, m.code_size) * 0.01)
        y = m(codes, torch.rand(9, 2))
        y.square().mean().backward()
        check(f'{name}: shape, finite, gradient reaches codes',
              y.shape == (2, 9, 3) and torch.isfinite(y).all().item() and codes.grad.abs().sum().item() > 0)
    for name in S.NAMES:
        m = S.build(name, 0)
        codes = torch.nn.Parameter(torch.randn(3, m.code_size) * 0.01)
        y = m(codes, torch.rand(3, 9, 3) * 2 - 1)
        y.square().mean().backward()
        check(f'{name}: shape, finite, gradient reaches codes',
              y.shape == (3, 9) and torch.isfinite(y).all().item() and codes.grad.abs().sum().item() > 0)


if __name__ == '__main__':
    test_superposition()
    test_vanilla_wrapper()
    test_no_entanglement()
    test_sdf_circuit()
    test_geometry_torch()
    test_all_models()
    print('\nALL TESTS PASSED' if not FAILED else f'\nFAILED: {FAILED}')
    raise SystemExit(1 if FAILED else 0)
