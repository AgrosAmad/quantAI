"""Shared paths, data, metrics and the training/code-fitting loops of the QVF paper benchmark.

Every model in this package uses the same interface: ``model(codes, coords) -> rgb`` with
``codes`` of shape (images, code_size), ``coords`` of shape (queries, 2) in [0, 1) as
(row, column), and ``rgb`` of shape (images, queries, 3) on the raw [0, 1] colour scale.
The training recipe is the QVF paper's (Sec. 5, App. B.2): Adam at 1e-3 for model and codes,
plateau scheduler (window 50 epochs, factor 0.9), 5,000 epochs, codes initialised N(0, 0.01),
loss = MSE + 1e-4 * mean ||z||. The paper does not state the batch size; we use batches of 10
images, the qvf_repro setting that reproduced the paper's 29.8 dB (29.76 +- 0.16 dB, group
"vanilla_collection"); qvf_repro's PAPER preset default of 50 gave lower scores.
"""
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
_REPRO_DATA = REPO / 'experiments/qvf_repro/data'
CIFAR_ROOT = Path(os.environ.get('QVF_CIFAR_ROOT', _REPRO_DATA if (_REPRO_DATA / 'cifar-10-batches-py').exists()
                                 else Path.home() / '.cache' / 'cifar10'))   # downloaded automatically if missing
STANFORD = REPO / 'experiments/qvf_project_z/data/stanford_dogs_maurice/prepared_256'
RESULTS = HERE / 'results'                                              # git-ignored by the repo rules

PAPER_RECIPE = {'epochs': 5000, 'batch_images': 10, 'lr': 1e-3, 'code_init_std': 0.01,
                'code_penalty': 1e-4, 'plateau_patience': 50, 'plateau_factor': 0.9}

# Numbers printed in the QVF paper (arXiv:2508.10900v2), for side-by-side reference only.
PAPER_REPORTED = {
    'table2_single_images_psnr': {'QVF (Gaussian)+ReLU': 30.06, 'QVF (Identity)+ReLU': 30.02,
                                  'QVF (Gaussian)+Sin': 32.59, 'QVF (Identity)+Sin': 32.67, 'QIREN': 31.03},
    'table3_collection_psnr': {'QVF (Gaussian)+ReLU': 29.8, 'QVF (Identity)+ReLU': 29.5, 'MLP+ReLU': 26.57,
                               'QVF (Gaussian)+Sin': 32.2, 'QVF (Identity)+Sin': 31.4, 'MLP+Sin': 29.2},
    'table3_shapes_mae_x1e3': {'QVF (Gaussian)+ReLU': 0.99, 'QVF (Identity)+ReLU': 1.10, 'MLP+ReLU (DeepSDF)': 1.43,
                               'QVF (Gaussian)+Sin': 0.27, 'QVF (Identity)+Sin': 0.32, 'MLP+Sin': 0.48},
    'table4_gate_noise_psnr': {'sigma': [0.0, 0.01, 0.05, 0.1], 'QVF (Gaussian)+ReLU': [30.06, 30.1, 28.42, 25.78]},
}


# ----------------------------------------------------------------------------- utilities
def device_from_env():
    if torch.cuda.is_available():
        if os.environ.get('CUDA_VISIBLE_DEVICES') is None:
            raise SystemExit('Set CUDA_VISIBLE_DEVICES to the GPU you were given before running.')
        return torch.device('cuda:0')
    return torch.device('cpu')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + '\n')
    tmp.replace(path)


def source_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob('*.py'))}


def run_dir(*parts):
    d = RESULTS.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def done(path):
    """A run is skipped when its result file exists, so interrupted queues can be restarted."""
    return Path(path).exists()


# ----------------------------------------------------------------------------- coordinates
def pixel_coordinates(height, width, device=None, centered=False):
    """Row-major (row/height, col/width); QVF convention. ``centered`` uses pixel centres."""
    r, c = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing='ij')
    off = 0.5 if centered else 0.0
    return torch.stack(((r + off) / height, (c + off) / width), -1).reshape(-1, 2).float()


# ----------------------------------------------------------------------------- data
CIFAR_CLASSES = {'airplane': 0, 'automobile': 1, 'bird': 2, 'cat': 3, 'deer': 4, 'dog': 5, 'frog': 6,
                 'horse': 7, 'ship': 8, 'truck': 9}


def cifar_dogs(split='train', first=0, count=50, cls=5):
    """The QVF paper's image collection: CIFAR-10 dogs in official order (qvf_repro convention).
    ``cls`` selects another class (used by the out-of-distribution test)."""
    import torchvision
    ds = torchvision.datasets.CIFAR10(str(CIFAR_ROOT), train=(split == 'train'), download=True)
    idx = np.flatnonzero(np.asarray(ds.targets) == cls)[first:first + count]
    if len(idx) != count:
        raise ValueError('Not enough dog images in the requested range')
    return torch.from_numpy(ds.data[idx]).float().div(255.), idx.tolist()       # (n, 32, 32, 3)


def stanford_dogs(split='train', count=50):
    arr = np.load(STANFORD / f'{split}.npy', mmap_mode='r')[:count]
    return torch.from_numpy(np.ascontiguousarray(arr)).float().div(255.)        # (n, 256, 256, 3)


def area_downsample(images, factor):
    n, h, w, c = images.shape
    return images.reshape(n, h // factor, factor, w // factor, factor, c).mean((2, 4))


def synthetic_images(n, size, seed=0):
    """Smoke-test data only (never used for results)."""
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, size, size, 3, generator=g)


# ----------------------------------------------------------------------------- metrics
def psnr_per_image(pred, target, pixels=None):
    """pred/target (n, P, 3) on [0, 1]; mean per-image PSNR, no clipping (repo convention)."""
    e = (pred - target)
    if pixels is not None:
        e = e[:, pixels]
    mse = e.double().square().mean((1, 2)).clamp_min(1e-30)
    psnr = -10 * torch.log10(mse)
    return {'psnr_db': psnr.mean().item(), 'psnr_std_over_images': psnr.std().item() if len(psnr) > 1 else 0.0,
            'mse': mse.mean().item(), 'per_image_psnr_db': psnr.tolist()}


def edge_mse(pred, target, size, pixels=None):
    """Mean squared finite-difference error; with ``pixels`` only pairs with both ends in the set."""
    e = (pred - target).reshape(len(pred), size, size, 3).double()
    m = torch.ones(size * size, dtype=torch.bool, device=pred.device)
    if pixels is not None:
        m = torch.zeros_like(m); m[pixels] = True
    m = m.reshape(size, size)
    h = (e[:, :, 1:] - e[:, :, :-1])[:, m[:, 1:] & m[:, :-1]]
    v = (e[:, 1:] - e[:, :-1])[:, m[1:] & m[:-1]]
    return 0.5 * (h.square().mean().item() + v.square().mean().item())


# ----------------------------------------------------------------------------- rendering
@torch.no_grad()
def render(model, codes, coords, image_chunk=16, query_chunk=1024):
    model.eval()
    out = torch.empty(len(codes), len(coords), 3, device=codes.device)
    for i in range(0, len(codes), image_chunk):
        for j in range(0, len(coords), query_chunk):
            out[i:i + image_chunk, j:j + query_chunk] = model(codes[i:i + image_chunk], coords[j:j + query_chunk])
    return out


# ----------------------------------------------------------------------------- training
def fit_collection(model, pixels, coords, recipe, seed, max_rows=65536, log=print):
    """QVF paper training: every epoch visits all images in random batches, all pixels of each.

    pixels (n, P, 3). Gradients are accumulated over row chunks of at most ``max_rows``
    (images x pixels) so memory-heavy models follow the identical objective.
    """
    device = pixels.device
    n, P, _ = pixels.shape
    g = torch.Generator(device='cpu').manual_seed(seed)
    codes = torch.nn.Parameter(torch.randn(n, model.code_size, generator=g).mul_(recipe['code_init_std']).to(device))
    opt_m = torch.optim.Adam(model.parameters(), lr=recipe['lr'])
    opt_c = torch.optim.Adam([codes], lr=recipe['lr'])
    scheds = [torch.optim.lr_scheduler.ReduceLROnPlateau(o, mode='min', factor=recipe['plateau_factor'],
                                                         patience=recipe['plateau_patience']) for o in (opt_m, opt_c)]
    rows_per_image = min(P, max(1, max_rows))
    images_per_chunk = max(1, max_rows // P)
    history, t0 = [], time.perf_counter()
    for epoch in range(recipe['epochs']):
        model.train()
        total, count = 0.0, 0
        for batch in torch.randperm(n, generator=g).split(recipe['batch_images']):
            batch = batch.to(device)
            opt_m.zero_grad(set_to_none=True); opt_c.zero_grad(set_to_none=True)
            denom = len(batch) * P * 3
            loss_value = 0.0
            for ib in batch.split(images_per_chunk):
                for q in range(0, P, rows_per_image):
                    sl = slice(q, q + rows_per_image)
                    y = model(codes[ib], coords[sl])
                    part = (y - pixels[ib][:, sl]).square().sum() / denom
                    part.backward()
                    loss_value += part.item()
            reg = recipe['code_penalty'] * codes[batch].norm(dim=1).mean()
            reg.backward()
            loss_value += reg.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f'non-finite loss at epoch {epoch}')
            opt_m.step(); opt_c.step()
            total += loss_value; count += 1
        for s in scheds:
            s.step(total)
        if epoch % max(1, recipe['epochs'] // 100) == 0 or epoch == recipe['epochs'] - 1:
            history.append([epoch, total / count])
        if epoch % max(1, recipe['epochs'] // 10) == 0 or epoch == recipe['epochs'] - 1:
            log(f'  epoch {epoch:5d}  loss {total / count:.6f}  lr {opt_m.param_groups[0]["lr"]:.2e}  '
                f'({time.perf_counter() - t0:.0f}s)')
    return codes, {'history_epoch_loss': history, 'train_seconds': time.perf_counter() - t0,
                   'final_lr': opt_m.param_groups[0]['lr']}


def fit_codes(model, pixels, coords, visible, steps, lr, penalty, seed, code_init_std=0.01, max_rows=65536):
    """MAP latent fitting with a frozen model (QVF paper Eq. 13): only the codes are optimised,
    on the ``visible`` pixel indices only. Returns the fitted codes."""
    device = pixels.device
    flags = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    try:
        model.eval()
        g = torch.Generator(device='cpu').manual_seed(seed)
        codes = torch.nn.Parameter(torch.randn(len(pixels), model.code_size, generator=g).mul_(code_init_std).to(device))
        opt = torch.optim.Adam([codes], lr=lr)
        vis = visible.to(device)
        rows_per_image = min(len(vis), max(1, max_rows))
        images_per_chunk = max(1, max_rows // len(vis))
        denom = len(pixels) * len(vis) * 3
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            for ib in torch.arange(len(pixels), device=device).split(images_per_chunk):
                for q in range(0, len(vis), rows_per_image):
                    v = vis[q:q + rows_per_image]
                    y = model(codes[ib], coords[v])
                    ((y - pixels[ib][:, v]).square().sum() / denom).backward()
            (penalty * codes.norm(dim=1).mean()).backward()
            opt.step()
    finally:
        for p, f in zip(model.parameters(), flags):
            p.requires_grad_(f)
    return codes.detach()
