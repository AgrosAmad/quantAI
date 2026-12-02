"""Pilot v2 tests. Run before any training (CPU, about a minute):

  python -m qvf_pilot_v2.tests

1. Circuits: 7-qubit spatial head (with and without CRY) and the 8-qubit superposition circuits
   (coherent and dephased) against explicit gate-matrix simulations in float64.
2. Pairing: models that should start identical do; the global RNG is untouched by model building.
3. Streams: image/pixel/evaluation streams are fixed functions of (seed, step) and differ across seeds.
4. Resume: a run interrupted mid-training and resumed gives the same weights as an uninterrupted run.
5. End to end: a smoke run of every model and the report.
"""
import math
import shutil
import tempfile
import time
from pathlib import Path

import torch

from . import models as M
from . import protocol as P
from . import run as R

FAILED = []


def check(name, ok, info=''):
    print(f'{name:70s} {info:22s} {"OK" if ok else "FAIL"}')
    if not ok:
        FAILED.append(name)


def kron_ops(n):
    I = torch.eye(2, dtype=torch.float64)
    def RY(t):
        c, s = math.cos(t / 2), math.sin(t / 2); return torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
    def op1(U, q):
        m = torch.ones(1, 1, dtype=torch.float64)
        for k in range(n): m = torch.kron(m, U if k == q else I)
        return m
    def ctrl(U, c, t):
        P0 = torch.diag(torch.tensor([1., 0.], dtype=torch.float64)); P1 = torch.diag(torch.tensor([0., 1.], dtype=torch.float64))
        A = torch.ones(1, 1, dtype=torch.float64); B = torch.ones(1, 1, dtype=torch.float64)
        for k in range(n):
            A = torch.kron(A, P0 if k == c else I); B = torch.kron(B, P1 if k == c else (U if k == t else I))
        return A + B
    return RY, op1, ctrl


def test_painter_circuits():
    for mode in ('quantum', 'no_entanglement'):
        m = M.build(mode, 0).double()
        with torch.no_grad():
            m.filters.normal_(0, 1); m.weights.normal_(0, 1)
        A = torch.randn(3, 5, 5, dtype=torch.float64)                 # (N, round, wire)
        m.angles = lambda codes, coords: A
        fast = m(torch.zeros(1, 336, dtype=torch.float64), torch.zeros(3, 2, dtype=torch.float64)).reshape(3, 3)
        RY, op1, ctrl = kron_ops(7)
        Z = [op1(torch.diag(torch.tensor([1., -1.], dtype=torch.float64)), q) for q in range(7)]
        err = 0.0
        for i in range(3):
            psi = torch.zeros(128, dtype=torch.float64); psi[0] = 1
            for w in range(5): psi = op1(RY(math.pi / 2), w) @ psi
            for r in range(5):
                for w in range(5): psi = op1(RY(float(A[i, r, w])), w) @ psi
                f = m.filters[r].detach()
                for a, b in m.pairs:
                    psi = op1(RY(float(f[0])), a) @ psi; psi = op1(RY(float(f[1])), b) @ psi
                    if mode == 'quantum':
                        psi = ctrl(RY(float(f[2])), a, b) @ psi; psi = ctrl(RY(float(f[3])), b, a) @ psi
                for q in range(7): psi = op1(RY(float(m.weights[q, r])), q) @ psi
            z = torch.stack([psi @ Zq @ psi for Zq in Z])
            ref = torch.stack((z[0] + z[3], z[1] + z[4], z[2]))
            err = max(err, (ref - fast[i]).abs().max().item())
        check(f'{mode}: circuit vs explicit 128x128 simulation', err < 1e-10, f'max diff {err:.1e}')


def explicit_super(m, centre, nbr, dephase):
    RY, op1, ctrl = kron_ops(8)
    Pk = lambda k: torch.kron(torch.diag(torch.eye(8, dtype=torch.float64)[k]), torch.eye(32, dtype=torch.float64))
    def deph(rho):
        out = torch.zeros_like(rho)
        for k in range(8):
            s = slice(32 * k, 32 * k + 32); out[s, s] = rho[s, s]
        return out
    psi = torch.full((256,), 1 / 16., dtype=torch.float64)
    rho = deph(torch.outer(psi, psi))
    f, w, al, be = (x.detach() for x in (m.filters, m.weights, m.alpha, m.beta))
    for r in range(5):
        Us = []
        for q in range(5):
            Us.append(op1(RY(float(centre[r, q])), 3 + q))
            Us.append(sum(Pk(k) @ op1(RY(float(nbr[k, r, q])), 3 + q) for k in range(8)))
        for a, b in m.pairs:
            Us += [op1(RY(float(f[r, 0])), 3 + a), op1(RY(float(f[r, 1])), 3 + b),
                   ctrl(RY(float(f[r, 2])), 3 + a, 3 + b), ctrl(RY(float(f[r, 3])), 3 + b, 3 + a)]
        Us += [op1(RY(float(w[q, r])), 3 + q) for q in range(5)]
        mix = []
        if r < 4:
            for j in range(3):
                mix += [op1(RY(float(al[r, j])), j), ctrl(RY(float(be[r, j])), 3 + M.CTRL[j], j)]
        for U in Us + mix: psi = U @ psi
        for U in Us: rho = U @ rho @ U.T
        if mix:
            for U in mix: rho = U @ rho @ U.T
            rho = deph(rho)
    probs = torch.diagonal(rho) if dephase else psi.square()
    return probs.reshape(8, 32)


def test_super_circuits():
    for mode in ('superposition', 'superposition_dephased'):
        m = M.build(mode, 0).double()
        with torch.no_grad():
            for t in (m.alpha, m.beta, m.filters, m.weights): t.normal_(0, 1)
        centre, nbr = torch.randn(2, 5, 5, dtype=torch.float64), torch.randn(2, 8, 5, 5, dtype=torch.float64)
        fast = m.dephased_probs(centre, nbr) if mode == 'superposition_dephased' else m.coherent_or_unmixed_probs(centre, nbr)
        err = max((fast[i] - explicit_super(m, centre[i], nbr[i], mode != 'superposition')).abs().max().item() for i in range(2))
        check(f'{mode}: circuit vs explicit 256x256 simulation', err < 1e-10, f'max diff {err:.1e}')
    a, b = M.build('superposition', 0).double(), M.build('superposition_dephased', 0).double()
    codes, coords = torch.randn(2, 336, dtype=torch.float64), torch.rand(7, 2, dtype=torch.float64)
    with torch.no_grad():
        a.alpha.normal_(0, 1); a.beta.normal_(0, 1); a.encoder[-1].weight.normal_(0, 1)
        b.load_state_dict(a.state_dict())
        d_mix = (a(codes, coords) - b(codes, coords)).abs().max().item()
        a.alpha.zero_(); a.beta.zero_(); b.alpha.zero_(); b.beta.zero_()
        d0 = (a(codes, coords) - b(codes, coords)).abs().max().item()
    check('no address mixing: coherent == dephased', d0 < 1e-12, f'{d0:.1e}')
    check('with address mixing: coherent != dephased', d_mix > 1e-4, f'{d_mix:.1e}')


def same(a, b, keys=None):
    sa, sb = a.state_dict(), b.state_dict()
    keys = keys or sa.keys()
    return all(torch.equal(sa[k], sb[k]) for k in keys)


def test_pairing_and_streams():
    torch.manual_seed(123); before = torch.rand(3)
    torch.manual_seed(123); built = {n: M.build(n, 1) for n in M.MODELS}; after = torch.rand(3)
    check('building models does not touch the global RNG', torch.equal(before, after))
    q, ne, tw = built['quantum'], built['no_entanglement'], built['classical_twin']
    check('quantum and no_entanglement start identical', same(q, ne))
    front = [k for k in q.state_dict() if k.startswith(('values', 'encoder'))]
    check('classical_twin front end == quantum front end', same(q, tw, front))
    s, d, u = built['superposition'], built['superposition_dephased'], built['superposition_no_interference']
    check('superposition and dephased start identical', same(s, d))
    shared = [k for k in s.state_dict() if k.startswith(('values', 'encoder', 'filters', 'weights'))]
    check('no_interference shares all non-fusion parameters with superposition', same(s, u, shared))
    check('init differs across seeds', not same(M.build('quantum', 0), M.build('quantum', 1)))
    check('image stream is a fixed function of (seed, step)',
          torch.equal(P.step_images(0, 5, 1024, 16), P.step_images(0, 5, 1024, 16)))
    check('pixel stream differs across seeds', not torch.equal(P.step_pixels(0, 5, 32), P.step_pixels(1, 5, 32)))
    px = P.step_pixels(0, 0, 32).reshape(-1, 2)
    d = (px[:, 1] - px[:, 0]).tolist()
    check('pixel pairs are horizontal (+1) then vertical (+32) neighbours', d[:32] == [1] * 32 and d[32:] == [32] * 32)
    vis, hid = P.eval_mask(256)
    check('evaluation mask: 256 visible + 768 hidden, disjoint', len(vis) == 256 and len(hid) == 768
          and len(set(vis.tolist()) | set(hid.tolist())) == 1024)


def test_resume_and_smoke():
    tmp = Path(tempfile.mkdtemp())
    try:
        p = P.protocol(smoke=True)
        train, test, _ = P.load_dogs(None, p, synthetic=True)
        data = (train, test, P.coordinates(32))
        for name in ('quantum', 'superposition_dephased'):
            R.prepare_output(tmp / 'a', p); R.prepare_output(tmp / 'b', p)
            R.run_one(name, 0, tmp / 'a', p, data, torch.device('cpu'), time.time() + 1e6)
            st = R.run_one(name, 0, tmp / 'b', p, data, torch.device('cpu'), time.time() + 1e6, stop_at_step=4)
            R.run_one(name, 0, tmp / 'b', p, data, torch.device('cpu'), time.time() + 1e6)
            fa = torch.load(tmp / 'a' / 'runs' / f'{name}_seed0' / 'final.pt', weights_only=False)
            fb = torch.load(tmp / 'b' / 'runs' / f'{name}_seed0' / 'final.pt', weights_only=False)
            ok = st == 'paused' and all(torch.allclose(fa['model'][k], fb['model'][k], atol=1e-6) for k in fa['model']) \
                and torch.allclose(fa['train_codes'], fb['train_codes'], atol=1e-6)
            check(f'{name}: interrupted + resumed run == uninterrupted run', ok)
        R.main(['--output', str(tmp / 'smoke'), '--smoke'])
        from . import report
        report.main(['--output', str(tmp / 'smoke')])
        text = (tmp / 'smoke' / 'REPORT.md').read_text()
        check('smoke run of all models + report', all(f'| {n} | 0 | pending' not in text for n in M.MODELS) and 'SMOKE' in text)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    test_painter_circuits()
    test_super_circuits()
    test_pairing_and_streams()
    test_resume_and_smoke()
    print('\nALL TESTS PASSED' if not FAILED else f'\nFAILED: {FAILED}')
    raise SystemExit(1 if FAILED else 0)
