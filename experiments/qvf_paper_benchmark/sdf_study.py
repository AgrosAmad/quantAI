"""3D signed-distance experiments of the QVF paper (Sec. 5.3, Sec. 5.4, App. F), run for QVF and ours.

  prepare      sample 100k signed distances per shape from three meshes (OBJ), DeepSDF-style
  train        fit the shape collection (Table 3, "3D Shapes" column: MAE)
  complete     shape completion from half of the samples (cropped along depth) with noise alpha
  interpolate  linear latent interpolation between two shapes, exported as meshes (needs scikit-image)

Models: qvf_sdf (QVF, 5 qubits, first-qubit read-out), mlp_sdf (DeepSDF-style ReLU MLP, paper's
baseline), spatial_sdf (ours: 3D notes grids, 7 spatial slots, 7-qubit star circuit).

Data: the paper uses three ShapeNet shapes. ShapeNet needs a (free) account, so it cannot be
downloaded automatically: put three meshes (e.g. ShapeNetCore.v2/<synset>/<id>/models/model_normalized.obj)
somewhere and pass them to ``prepare``.

  python -m experiments.qvf_paper_benchmark.sdf_study prepare --meshes a.obj b.obj c.obj
  CUDA_VISIBLE_DEVICES=0 python -m experiments.qvf_paper_benchmark.sdf_study train --model spatial_sdf --seed 0
"""
import argparse
import math
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments.qvf_repro.qvf_fast import MLPEmbedding, FastQuantumLayer, positional_embedding
from . import common as C
from . import geometry as G
from .superposition import ry, cry

NAMES = ('qvf_sdf', 'mlp_sdf', 'spatial_sdf')
LABELS = {'qvf_sdf': 'QVF (Gaussian)+ReLU [paper method]', 'mlp_sdf': 'MLP+ReLU / DeepSDF [paper baseline]',
          'spatial_sdf': 'Spatial QVF-3D, 7q [ours]'}
CLAMP = 0.1          # DeepSDF clamped L1 loss
FREQ = 6
SAMPLES = 100_000


# ------------------------------------------------------------------------------ models
class QVFSDF(nn.Module):
    """QVF for SDFs: code + positional encoding -> energies -> 32 amplitudes -> 5-qubit circuit -> <Z_0>."""
    def __init__(self, code=64):
        super().__init__()
        self.code_size = code
        self.embed = MLPEmbedding(3 + 6 * FREQ + code, 128, 32, 3)
        self.quantum = FastQuantumLayer(5, 5, False, 0.1)

    def forward(self, codes, pts):                      # codes (B, L), pts (B, Q, 3) -> (B, Q)
        x = torch.cat((codes[:, None].expand(-1, pts.shape[1], -1), positional_embedding(pts, FREQ)), -1)
        return self.quantum(self.embed(x.flatten(0, 1)))[:, 0].reshape(pts.shape[:2])

    def quantum_parameters(self):
        return [self.quantum.weights, self.quantum.cond]


class MLPSDF(nn.Module):
    def __init__(self, code=64):
        super().__init__()
        self.code_size = code
        self.embed = MLPEmbedding(3 + 6 * FREQ + code, 128, 1, 3, amplitude_output=False)

    def forward(self, codes, pts):
        x = torch.cat((codes[:, None].expand(-1, pts.shape[1], -1), positional_embedding(pts, FREQ)), -1)
        return self.embed(x.flatten(0, 1))[:, 0].reshape(pts.shape[:2])

    def quantum_parameters(self):
        return []


OFFSETS3 = ((0, 0, 0), (-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))


class SpatialSDF(nn.Module):
    """Ours in 3D: per-shape notes grids at 3 scales; centre + 6 face neighbours -> 7 data wires;
    5 rounds of uploads and a star block (centre wire 0); SDF = <Z> of the centre wire."""
    def __init__(self, seed, grid_sizes=(4, 8, 16), width=128, rounds=5):
        super().__init__()
        self.grid_sizes, self.rounds = tuple(grid_sizes), rounds
        self.code_size = 4 * sum(s ** 3 for s in self.grid_sizes)
        g = torch.Generator().manual_seed(seed + 3001)
        self.values = nn.ModuleList(nn.Linear(4, 4) for _ in self.grid_sizes)
        self.encoder = MLPEmbedding(12 + 3 + 6 * FREQ + 3, width, rounds, 3, amplitude_output=False)
        for m in list(self.values) + list(self.encoder.layers):
            b = 1 / math.sqrt(m.in_features)
            with torch.no_grad():
                m.weight.copy_(torch.rand(m.weight.shape, generator=g) * 2 * b - b)
                m.bias.copy_(torch.rand(m.bias.shape, generator=g) * 2 * b - b)
        with torch.no_grad():
            self.encoder.layers[-1].weight.copy_(torch.randn(self.encoder.layers[-1].weight.shape, generator=g) * 0.01)
            self.encoder.layers[-1].bias.zero_()
        self.filters = nn.Parameter(torch.randn(rounds, 4, generator=g) * 0.1)
        self.weights = nn.Parameter(torch.randn(7, rounds, generator=g) * 0.1)
        self.register_buffer('offsets', torch.tensor(OFFSETS3, dtype=torch.float32), persistent=False)
        self.pairs = [(0, i) for i in range(1, 7)]

    def block(self, r):
        st = torch.eye(128, device=self.filters.device, dtype=self.filters.dtype).reshape(128, *[2] * 7)
        f = self.filters[r]
        for a, b in self.pairs:
            st = ry(st, f[0], a); st = ry(st, f[1], b)
            st = cry(st, f[2], a, b); st = cry(st, f[3], b, a)
        for q in range(7):
            st = ry(st, self.weights[q, r], q)
        return st.reshape(128, 128)

    def forward(self, codes, pts):
        B, Q, _ = pts.shape
        feats, start = [], 0
        for k, s in enumerate(self.grid_sizes):
            n = 4 * s ** 3
            grid = codes[:, start:start + n].reshape(B, 4, s, s, s)
            start += n
            spots = pts[:, :, None] + self.offsets[None, None] * (2 / (s - 1))          # one cell apart
            # grid_sample: last dim is (x, y, z) -> (W, H, D); used consistently for all spots
            raw = F.grid_sample(grid, spots.reshape(B, Q * 7, 1, 1, 3), mode='bilinear',
                                padding_mode='border', align_corners=True)            # (B, 4, Q*7, 1, 1)
            feats.append(self.values[k](raw.reshape(B, 4, Q, 7).permute(0, 2, 3, 1)))
        feats = torch.cat(feats, -1)                                                    # (B, Q, 7, 12)
        pos = positional_embedding(pts, FREQ)[:, :, None].expand(-1, -1, 7, -1)
        role = self.offsets[None, None].expand(B, Q, -1, -1)
        angles = math.pi * torch.tanh(self.encoder(torch.cat((feats, pos, role), -1)))   # (B, Q, 7, rounds)
        a = angles.reshape(B * Q, 7, self.rounds)
        N = len(a)
        state = torch.full((N, 128), 1 / math.sqrt(128), device=pts.device, dtype=a.dtype).reshape(N, *[2] * 7)   # |+>^7
        for r in range(self.rounds):
            for w in range(7):
                state = ry(state, a[:, w, r], w)
            state = (state.reshape(N, 128) @ self.block(r)).reshape(N, *[2] * 7)
        p = state.reshape(N, 2, 64).square().sum(-1)                                   # wire 0 marginal
        return (p[:, 0] - p[:, 1]).reshape(B, Q)

    def quantum_parameters(self):
        return [self.filters, self.weights]


def build(name, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return {'qvf_sdf': lambda: QVFSDF(), 'mlp_sdf': lambda: MLPSDF(), 'spatial_sdf': lambda: SpatialSDF(seed)}[name]()


def max_points(name):
    return {'spatial_sdf': 8192}.get(name, 32768)


# ------------------------------------------------------------------------------ data
def data_path(smoke):
    return C.run_dir('smoke' if smoke else '', 'sdf') / 'samples.npz'


def cmd_prepare(args, device):
    path = data_path(args.smoke)
    if args.smoke:
        v = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
        f = np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
        meshes = [(v, f), (v * [1, .6, 1], f), (v * [.6, 1, .8], f)]
        names = ['cube', 'box_a', 'box_b']
    else:
        if not args.meshes or len(args.meshes) != 3:
            raise SystemExit('Pass exactly three meshes with --meshes (the paper uses three ShapeNet shapes)')
        meshes = [G.load_obj(m) for m in args.meshes]
        names = [str(m) for m in args.meshes]
    n = 2000 if args.smoke else SAMPLES
    rng = np.random.default_rng(20261124)
    out = {}
    for i, (v, f) in enumerate(meshes):
        v = G.normalise(v)
        vt, ft = torch.tensor(v, device=device), torch.tensor(f, device=device)
        for split in ('train', 'fresh'):
            pts = G.query_points(v, f, n, rng)
            t0 = time.perf_counter()
            sdf = G.signed_distance(torch.tensor(pts, device=device), vt, ft, torch, point_chunk=2048, face_chunk=2048).cpu().numpy()
            out[f'{split}_points_{i}'], out[f'{split}_sdf_{i}'] = pts.astype(np.float32), sdf.astype(np.float32)
            print(f'shape {i} {split}: {n} samples in {time.perf_counter() - t0:.1f}s, inside fraction {(sdf < 0).mean():.3f}')
        out[f'surface_{i}'] = G.sample_surface(v, f, 30000, rng).astype(np.float32)
    np.savez_compressed(path, names=np.array(names), **out)
    print('saved', path)


def load(split, smoke, device):
    d = np.load(data_path(smoke))
    pts = torch.tensor(np.stack([d[f'{split}_points_{i}'] for i in range(3)]), device=device)
    sdf = torch.tensor(np.stack([d[f'{split}_sdf_{i}'] for i in range(3)]), device=device)
    return pts, sdf, d


# ------------------------------------------------------------------------------ metrics
@torch.no_grad()
def predict(model, codes, pts, chunk=16384):
    model.eval()
    return torch.cat([model(codes, pts[:, i:i + chunk]) for i in range(0, pts.shape[1], chunk)], 1)


def mae(pred, sdf, mask=None):
    e = (pred - sdf).abs()
    ec = (pred.clamp(-CLAMP, CLAMP) - sdf.clamp(-CLAMP, CLAMP)).abs()
    if mask is not None:
        e, ec = e[mask], ec[mask]
    return {'mae': e.mean().item(), 'mae_clamped': ec.mean().item()}


@torch.no_grad()
def sdf_grid(model, code, res, device):
    lin = torch.linspace(-1, 1, res, device=device)
    xyz = torch.stack(torch.meshgrid(lin, lin, lin, indexing='ij'), -1).reshape(1, -1, 3)
    return predict(model, code[None], xyz).reshape(res, res, res).cpu().numpy()


# ------------------------------------------------------------------------------ training
def fit(model, codes, pts, sdf, epochs, seed, train_model=True, max_pts=32768, log=print):
    """Paper recipe: Adam 1e-3, plateau scheduler (50, 0.9); clamped L1 (DeepSDF) + 1e-4 mean ||z||.
    One epoch = one pass over all samples of every shape in shuffled point batches."""
    r = C.PAPER_RECIPE
    params = [{'params': [codes]}] + ([{'params': model.parameters()}] if train_model else [])
    opt = torch.optim.Adam(params, lr=r['lr'])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=r['plateau_factor'], patience=r['plateau_patience'])
    g = torch.Generator().manual_seed(seed)
    n = pts.shape[1]
    t0 = time.perf_counter()
    for epoch in range(epochs):
        total, steps = 0.0, 0
        model.train()
        for idx in torch.randperm(n, generator=g).to(pts.device).split(max_pts):
            opt.zero_grad(set_to_none=True)
            pred = model(codes, pts[:, idx])
            loss = (pred.clamp(-CLAMP, CLAMP) - sdf[:, idx].clamp(-CLAMP, CLAMP)).abs().mean() \
                + r['code_penalty'] * codes.norm(dim=1).mean()
            loss.backward(); opt.step()
            total += loss.item(); steps += 1
        sched.step(total)
        if epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
            log(f'  epoch {epoch:5d} loss {total / steps:.6f} ({time.perf_counter() - t0:.0f}s)')
    return time.perf_counter() - t0


def ckpt(name, seed, smoke):
    return C.run_dir('smoke' if smoke else '', 'sdf') / f'{name}_seed{seed}.pt'


def cmd_train(args, device):
    out = C.run_dir('smoke' if args.smoke else '', 'sdf')
    result_path = out / f'{args.model}_seed{args.seed}.json'
    if C.done(result_path):
        print('exists, skipping:', result_path); return
    pts, sdf, d = load('train', args.smoke, device)
    model = build(args.model, args.seed).to(device)
    g = torch.Generator().manual_seed(args.seed)
    codes = nn.Parameter(torch.randn(3, model.code_size, generator=g).mul_(0.01).to(device))
    epochs = 2 if args.smoke else args.epochs
    seconds = fit(model, codes, pts, sdf, epochs, args.seed, max_pts=max_points(args.model))
    torch.save({'model': model.state_dict(), 'codes': codes.detach().cpu()}, ckpt(args.model, args.seed, args.smoke))
    fresh_pts, fresh_sdf, _ = load('fresh', args.smoke, device)
    result = {'experiment': '3D shape collection (QVF paper Table 3, 3D column)', 'model': args.model,
              'label': LABELS[args.model], 'seed': args.seed, 'epochs': epochs, 'train_seconds': seconds,
              'shared_parameters': sum(p.numel() for p in model.parameters()),
              'trainable_circuit_parameters': sum(p.numel() for p in model.quantum_parameters()),
              'code_values_per_shape': model.code_size,
              'training_samples': mae(predict(model, codes.detach(), pts), sdf),
              'fresh_samples': mae(predict(model, codes.detach(), fresh_pts), fresh_sdf),
              'shapes': [str(x) for x in d['names']]}
    res = 32 if args.smoke else 128
    chamfers = []
    for i in range(3):
        grid = sdf_grid(model, codes.detach()[i], res, device)
        if G.marching_cubes_obj(grid, out / f'{args.model}_seed{args.seed}_shape{i}.obj'):
            vv, _ = G.load_obj(out / f'{args.model}_seed{args.seed}_shape{i}.obj')
            surf = d[f'surface_{i}']
            take = np.random.default_rng(0).choice(len(vv), size=min(len(vv), len(surf)), replace=False)
            chamfers.append(G.chamfer(torch.tensor(vv[take], device=device), torch.tensor(surf, device=device, dtype=torch.float64), torch, chunk=1024))
    result['chamfer_l2_mean'] = float(np.mean(chamfers)) if len(chamfers) == 3 else None
    result['source_sha256'] = C.source_hashes(); result['smoke'] = args.smoke
    C.write_json(result_path, result)
    print(f'{args.model}: MAE {1e3 * result["training_samples"]["mae"]:.3f}e-3 (train samples), '
          f'{1e3 * result["fresh_samples"]["mae"]:.3f}e-3 (fresh samples)')


def cmd_complete(args, device):
    out = C.run_dir('smoke' if args.smoke else '', 'sdf')
    result_path = out / f'complete_{args.model}_seed{args.seed}.json'
    if C.done(result_path):
        print('exists, skipping:', result_path); return
    model = build(args.model, args.seed).to(device)
    model.load_state_dict(torch.load(ckpt(args.model, args.seed, args.smoke), map_location=device)['model'])
    for p in model.parameters():
        p.requires_grad_(False)
    pts, sdf, _ = load('fresh', args.smoke, device)
    visible = pts[..., 2] <= 0                       # "cropping half of the samples along the depth dimension"
    result = {'experiment': 'shape completion (QVF paper App. F)', 'model': args.model, 'seed': args.seed,
              'visible': 'z <= 0 half of fresh samples', 'noise': 'Gaussian noise of std alpha on visible point positions'}
    steps = 3 if args.smoke else args.code_epochs
    for alpha in (0.0, 0.005, 0.01, 0.02, 0.03):
        g = torch.Generator().manual_seed(int(alpha * 1e4) + args.seed)
        k = min(int(visible[i].sum()) for i in range(3))
        vis_pts = torch.stack([pts[i][visible[i]][:k] for i in range(3)])
        vis_sdf = torch.stack([sdf[i][visible[i]][:k] for i in range(3)])
        noisy = vis_pts + alpha * torch.randn(vis_pts.shape, generator=g).to(device)
        codes = nn.Parameter(torch.randn(3, model.code_size, generator=g).mul_(0.01).to(device))
        fit(model, codes, noisy, vis_sdf, steps, args.seed, train_model=False, max_pts=max_points(args.model), log=lambda *_: None)
        pred = predict(model, codes.detach(), pts)
        result[f'alpha_{alpha}'] = {'hidden_half': mae(pred, sdf, ~visible), 'visible_half': mae(pred, sdf, visible)}
        print(f'alpha {alpha}: hidden-half MAE {1e3 * result[f"alpha_{alpha}"]["hidden_half"]["mae"]:.3f}e-3')
    result['source_sha256'] = C.source_hashes(); result['smoke'] = args.smoke
    C.write_json(result_path, result)


def cmd_interpolate(args, device):
    out = C.run_dir('smoke' if args.smoke else '', 'sdf', 'interpolation')
    model = build(args.model, args.seed).to(device)
    ck = torch.load(ckpt(args.model, args.seed, args.smoke), map_location=device)
    model.load_state_dict(ck['model'])
    codes = ck['codes'].to(device)
    res = 32 if args.smoke else 128
    for k, a in enumerate(np.linspace(0, 1, 6)):
        z = (1 - a) * codes[0] + a * codes[1]
        ok = G.marching_cubes_obj(sdf_grid(model, z, res, device), out / f'{args.model}_seed{args.seed}_step{k}.obj')
        print(f'alpha {a:.1f}: {"mesh saved" if ok else "no mesh (install scikit-image or no surface)"}')


COMMANDS = {'prepare': cmd_prepare, 'train': cmd_train, 'complete': cmd_complete, 'interpolate': cmd_interpolate}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=COMMANDS)
    p.add_argument('--model', choices=NAMES, default='qvf_sdf')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--meshes', nargs='*')
    p.add_argument('--epochs', type=int, default=5000, help="paper: 5,000 epochs")
    p.add_argument('--code-epochs', type=int, default=300, help='completion: epochs of code-only fitting')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    device = torch.device('cpu') if args.smoke else C.device_from_env()
    COMMANDS[args.command](args, device)


if __name__ == '__main__':
    main()
