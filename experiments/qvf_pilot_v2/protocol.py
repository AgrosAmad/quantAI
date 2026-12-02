"""Pilot v2 protocol: everything that must stay fixed across models and seeds.

Change from pilot v1 (the only intended scientific change): every random quantity comes from
its own named stream, derived from (seed, stream name, step). Model initialisation can no
longer shift which images or pixels a model is trained on, and runs resume exactly.
Everything else (data, architectures, recipe, evaluation) is kept as in pilot v1.
"""
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

VERSION = 'qvf_pilot_v2.0'
HERE = Path(__file__).resolve().parent

PROTOCOL = {
    'version': VERSION,
    'dataset': 'CIFAR-10, class 5 (dog), official order',
    'train_images': 1024,            # first 1024 training-set dogs (same as pilot v1)
    'test_images': 32,               # first 32 test-set dogs (same as pilot v1)
    'image_size': 32,
    'coordinates': 'row, col = linspace(0, 1, 32) (pilot v1 convention, kept unchanged)',
    'steps': 10_000,
    'batch_images': 16,              # drawn with replacement each step
    'pixel_pairs': 32,               # 32 horizontal + 32 vertical neighbour pairs = 128 pixels per image, shared in a batch
    'lr': 1e-3,                      # one Adam optimiser over model and codes (pilot v1)
    'code_init_std': 0.01,
    'code_penalty': 1e-4,            # x mean L2 norm of the batch codes
    'edge_weight': 0.5,
    'completion_visible_pixels': 256,
    'completion_steps': 1000,
    'completion_queries_per_step': 128,
    'completion_lr': 1e-3,
    'probe_train_images': 64,
    'seeds': [0, 1, 2],
    'checkpoint_every': 500,
    'streams': {
        'init': 'model parameters, stream (seed, "init"); identical for models that share parameter shapes',
        'codes': 'training codes, stream (seed, "codes"); identical across all models (all use 336 values)',
        'images': 'images of step t, stream (seed, "images", t); identical across models',
        'pixels': 'pixel pairs of step t, stream (seed, "pixels", t); identical across models',
        'eval_mask': 'visible completion pixels, stream (0, "eval_mask"); identical across models and seeds',
        'eval_codes': 'completion code init, stream (seed, "eval_codes"); identical across models',
        'eval_queries': 'completion queries of step t, stream (seed, "eval_queries", t); identical across models',
    },
}
SMOKE = {'train_images': 8, 'test_images': 4, 'steps': 6, 'completion_steps': 3, 'probe_train_images': 4,
         'checkpoint_every': 3, 'batch_images': 4}


def protocol(smoke=False):
    p = dict(PROTOCOL)
    if smoke:
        p.update(SMOKE)
        p['smoke'] = True
    return p


def protocol_hash(p):
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------ random streams
def stream_seed(seed, name, step=0):
    return int(hashlib.sha256(f'{VERSION}|{seed}|{name}|{step}'.encode()).hexdigest()[:15], 16)


def gen(seed, name, step=0):
    """A fresh CPU generator for one named stream (and step). Never use the global RNG."""
    return torch.Generator().manual_seed(stream_seed(seed, name, step))


def step_images(seed, step, n_images, batch):
    return torch.randint(0, n_images, (batch,), generator=gen(seed, 'images', step))


def step_pixels(seed, step, n_pairs, size=32):
    """n horizontal + n vertical neighbour pairs; consecutive entries form one pair."""
    g = gen(seed, 'pixels', step)
    r = torch.randint(0, size, (n_pairs,), generator=g); c = torch.randint(0, size - 1, (n_pairs,), generator=g)
    h = torch.stack((r * size + c, r * size + c + 1), 1)
    r2 = torch.randint(0, size - 1, (n_pairs,), generator=g); c2 = torch.randint(0, size, (n_pairs,), generator=g)
    v = torch.stack((r2 * size + c2, (r2 + 1) * size + c2), 1)
    return torch.cat((h, v)).flatten()


def eval_mask(n_visible, size=32):
    perm = torch.randperm(size * size, generator=gen(0, 'eval_mask'))
    return perm[:n_visible].sort().values, perm[n_visible:].sort().values


# ------------------------------------------------------------------ data
def coordinates(size=32, device=None):
    g = torch.linspace(0, 1, size)
    yy, xx = torch.meshgrid(g, g, indexing='ij')
    return torch.stack((yy, xx), -1).reshape(-1, 2).to(device)


def load_dogs(root, p, synthetic=False):
    """Returns train (n,1024,3), test (m,1024,3) float32 in [0,1] and a record of the exact data."""
    if synthetic:
        g = torch.Generator().manual_seed(7)
        tr = torch.rand(p['train_images'], 1024, 3, generator=g)
        te = torch.rand(p['test_images'], 1024, 3, generator=g)
        return tr, te, {'synthetic': True}
    import torchvision
    out, record = [], {}
    for split, n in (('train', p['train_images']), ('test', p['test_images'])):
        ds = torchvision.datasets.CIFAR10(str(root), train=(split == 'train'), download=True)
        idx = np.flatnonzero(np.asarray(ds.targets) == 5)[:n]
        arr = ds.data[idx]
        record[f'{split}_dataset_indices'] = idx.tolist()
        record[f'{split}_uint8_sha256'] = hashlib.sha256(arr.tobytes()).hexdigest()
        out.append(torch.from_numpy(arr).float().div(255.).reshape(n, -1, 3))
    return out[0], out[1], record


# ------------------------------------------------------------------ provenance
def environment():
    env = {'python': sys.version.split()[0], 'torch': torch.__version__, 'numpy': np.__version__,
           'platform': platform.platform(), 'cuda': torch.version.cuda,
           'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           'colab': 'google.colab' in sys.modules, 'kaggle': Path('/kaggle').exists()}
    try:
        import torchvision
        env['torchvision'] = torchvision.__version__
    except ImportError:
        pass
    return env


def source_hashes():
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(HERE.glob('*.py'))}
