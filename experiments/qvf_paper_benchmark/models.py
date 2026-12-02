"""Model registry for the 2D image benchmark. All models share ``model(codes, coords) -> rgb``.

Baselines (the QVF paper's methods, audited implementations from qvf_repro / Project Z):
  qvf            QVF, Gaussian init, ReLU, 64-value code (paper Table 3 "Ours(Gaussian)+ReLU")
  qvf_sin        the same with SIREN-style sine activations (our reading of "+Sin"; see qvf_repro)
  mlp            the paper's classical baseline: same trunk, no circuit (Table 3 "MLP+ReLU")
  qvf_code336    QVF with a 336-value code: storage-matched control for the spatial models
Ours:
  spatial        Project Z spatial_reference: multiscale notes grids, 5 spatial slots, 7-qubit star circuit
  attention5q    Project Z attention_chain5: multiscale grids with classical attention, 5-qubit chain
                 circuit with amplitude encoding (the strongest completed Z8 method)
  superposition  8 qubits: 5 content + 3 address qubits over the 8 neighbours of a 3x3 window
Attribution controls for ours (ablations):
  spatial_twin            spatial front end, circuit replaced by an 8-wide LeakyReLU MLP
  spatial_no_entanglement spatial with every CRY gate removed (same parameters, product-state circuit)
  superposition_dephased  identical circuit and parameters, address made classical around mixing
"""
import math

import torch
from torch import nn

from experiments.qvf_repro.qvf_fast import MLPEmbedding, QVFImage, MLPImage, positional_embedding, parity_decode
from experiments.qvf_project_z.hires_models import build_model as build_hires
from .superposition import SuperField

NAMES = ('qvf', 'qvf_sin', 'mlp', 'qvf_code336', 'spatial', 'attention5q', 'spatial_twin', 'spatial_no_entanglement',
         'superposition', 'superposition_dephased')
OURS = ('spatial', 'attention5q', 'superposition')
LABELS = {
    'qvf': 'QVF (Gaussian)+ReLU [paper method]', 'qvf_sin': 'QVF (Gaussian)+Sin [paper method]',
    'mlp': 'MLP+ReLU [paper classical baseline]', 'qvf_code336': 'QVF, storage-matched code (336 values at 32 px, 1344 at 64 px) [control]',
    'spatial': 'Spatial QVF, 7q [ours]', 'attention5q': 'Attention + QVF, 5q [ours, best Z8]',
    'spatial_twin': 'Spatial, classical head [ablation]',
    'spatial_no_entanglement': 'Spatial, no entanglement [ablation]',
    'superposition': 'Neighbour superposition, 8q [ours]',
    'superposition_dephased': 'Superposition, dephased [control]',
}


def grid_sizes_for(size):
    """Project Z rule: grids at size/16, size/8, size/4 (32px -> 2, 4, 8; 256px -> 16, 32, 64)."""
    return (max(2, size // 16), max(2, size // 8), max(2, size // 4))


def frequencies_for(size):
    """Positional-encoding depth used by the repo: 32px -> 6, 64px -> 7, 256px -> 9."""
    return int(round(math.log2(size))) + 1


class _Vanilla(nn.Module):
    """QVFImage / MLPImage behind the shared interface (released conventions, scale-1 encoding)."""
    def __init__(self, cfg, quantum=True):
        super().__init__()
        self.cfg_dict = cfg
        self.field = QVFImage(cfg) if quantum else MLPImage(cfg)
        self.code_size = cfg['latent_size']
        self.quantum = quantum

    def forward(self, codes, coords):
        pos = positional_embedding(coords, self.cfg_dict['L_embed'])
        x = torch.cat((codes[:, None].expand(-1, len(coords), -1), pos[None].expand(len(codes), -1, -1)), -1)
        return self.field(x.flatten(0, 1)).reshape(len(codes), len(coords), 3)

    # finite-shot / noise helpers -------------------------------------------------
    def quantum_parameters(self):
        return [self.field.quantum.weights, self.field.quantum.cond] if self.quantum else []

    def probabilities(self, codes, coords):
        pos = positional_embedding(coords, self.cfg_dict['L_embed'])
        x = torch.cat((codes[:, None].expand(-1, len(coords), -1), pos[None].expand(len(codes), -1, -1)), -1)
        amp = self.field.embedder(x.flatten(0, 1))
        state = amp @ self.field.quantum.circuit_matrix()
        return state.square()

    def readout(self, probs):
        z = probs @ self.field.quantum.signs.to(probs.dtype)
        return parity_decode(z, 3)


def vanilla_cfg(size, latent=64, activation='relu'):
    return {'L_embed': frequencies_for(size), 'latent_size': latent, 'hid_dim': 128, 'out_dim': 32,
            'num_hidden_layers_energy': 3, 'skip_connection': False, 'num_repetations': 5,
            'use_identity_block': False, 'gaussian_std': 0.1, 'output_channels': 3, 'use_parity': True,
            'activation': activation}


def _block_without_cry(head):
    """QuantumHead.block_matrix with every CRY removed (same single-qubit gates and order)."""
    from experiments.qvf_repro.qvf_fast import _apply_ry
    def block_matrix(layer):
        q = head.n_qubits; d = 2 ** q
        state = torch.eye(d, dtype=torch.float64).reshape(d, *([2] * q))
        w = head.weights.to('cpu', torch.float64); f = head.filters.to('cpu', torch.float64)[layer, 0]
        for a, b in head.pairs:
            state = _apply_ry(state, f[0], a + 1); state = _apply_ry(state, f[1], b + 1)
        for wire in range(q):
            state = _apply_ry(state, w[wire, layer], wire + 1)
        return state.reshape(d, d).to(head.weights.device, head.weights.dtype)
    return block_matrix


class _Hires(nn.Module):
    """Project Z HiresField behind the shared interface (spatial_reference or attention_chain5)."""
    def __init__(self, seed, size, arch='spatial_reference', entangle=True):
        super().__init__()
        self.net = build_hires(arch, seed, image_size=size, grid_sizes=grid_sizes_for(size),
                               frequencies=frequencies_for(size), width=128)
        self.code_size = self.net.cfg.latent_dim
        if not entangle:
            if self.net.heads[0].extra != 'none':
                raise ValueError('no-entanglement ablation defined for the plain head only')
            for h in self.net.heads:
                h.block_matrix = _block_without_cry(h)

    def forward(self, codes, coords):
        return self.net(codes, coords)

    def quantum_parameters(self):
        return [p for h in self.net.heads for p in (h.weights, h.filters)]

    def probabilities(self, codes, coords):
        _, probs, _ = self.net.trace(codes, coords)
        return probs[0]

    def readout(self, probs):
        return self.net.read_probabilities([probs])


class SpatialTwin(nn.Module):
    """Same spatial front end as ``spatial``; the 7-qubit circuit is replaced by a tiny MLP on the
    cosines/sines of the same 25 upload angles (LeakyReLU, so the head cannot 'die')."""
    def __init__(self, seed, size, width=8):
        super().__init__()
        self.base = build_hires('spatial_reference', seed, image_size=size, grid_sizes=grid_sizes_for(size),
                                frequencies=frequencies_for(size), width=128)
        self.base.heads = nn.ModuleList()                       # circuit removed
        self.code_size = self.base.cfg.latent_dim
        g = torch.Generator().manual_seed(seed + 7001)
        self.head = nn.Sequential(nn.Linear(50, width), nn.LeakyReLU(), nn.Linear(width, width), nn.LeakyReLU(),
                                  nn.Linear(width, 3))
        for m in self.head:
            if isinstance(m, nn.Linear):
                bound = 1 / math.sqrt(m.in_features)
                with torch.no_grad():
                    m.weight.copy_(torch.rand(m.weight.shape, generator=g) * 2 * bound - bound)
                    m.bias.copy_(torch.rand(m.bias.shape, generator=g) * 2 * bound - bound)

    def forward(self, codes, coords):
        b = self.base
        feats = b.spatial_features(codes, coords)
        pos = positional_embedding(coords, b.cfg.frequencies)[None, :, None].expand(len(codes), -1, 5, -1)
        roles = b.offsets.to(codes.dtype)[None, None].expand(len(codes), len(coords), -1, -1)
        angles = math.pi * b.encoder(torch.cat((feats, pos, roles), -1).flatten(0, 2)).tanh()
        angles = angles.reshape(len(codes) * len(coords), 25)
        return self.head(torch.cat((angles.cos(), angles.sin()), -1)).reshape(len(codes), len(coords), 3)

    def quantum_parameters(self):
        return []


def build(name, seed, size=32):
    if name not in NAMES:
        raise ValueError(name)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if name == 'qvf':
            return _Vanilla(vanilla_cfg(size))
        if name == 'qvf_sin':
            return _Vanilla(vanilla_cfg(size, activation='sin'))
        if name == 'mlp':
            return _Vanilla(vanilla_cfg(size), quantum=False)
        if name == 'qvf_code336':
            return _Vanilla(vanilla_cfg(size, latent=4 * sum(s * s for s in grid_sizes_for(size))))
        if name == 'spatial':
            return _Hires(seed, size)
        if name == 'spatial_no_entanglement':
            return _Hires(seed, size, entangle=False)
        if name == 'attention5q':
            return _Hires(seed, size, arch='attention_chain5')
        if name == 'spatial_twin':
            return SpatialTwin(seed, size)
        return SuperField(name, seed, grid_sizes=grid_sizes_for(size), frequencies=frequencies_for(size))


def max_rows(name):
    """Row budget per backward pass (identical objective, only memory changes)."""
    return {'superposition_dephased': 2048, 'superposition': 16384}.get(name, 65536)


def describe(model):
    total = sum(p.numel() for p in model.parameters())
    q = sum(p.numel() for p in model.quantum_parameters()) if hasattr(model, 'quantum_parameters') else 0
    return {'shared_parameters': total, 'trainable_circuit_parameters': q, 'code_values_per_image': model.code_size}
