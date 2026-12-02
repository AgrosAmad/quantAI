"""2D experiments of the QVF paper, run identically for the paper's method and ours.

  collection   Table 3: 50 CIFAR-10 dogs fitted jointly (5,000 epochs, batches of 10 images)
  single       Table 2: images fitted one at a time (batch of 1, same recipe)
  inpaint      App. E: frozen collection model, fresh codes fitted to half of the pixels
  interpolate  Sec. 5.4: linear interpolation between fitted codes (figures)
  noise        App. C / Table 4: Gaussian perturbation of the trainable circuit angles
  shots        App. D: finite-shot read-out of the fitted collection
  superres     extra application: fit 64x64 images, render 256x256, compare with the true 256x256
  ood          extra: out-of-distribution completion. The collection model (trained on dogs) completes
               new test images of dogs and of other CIFAR-10 classes; how much does quality drop?

Usage (from the repository root):
  CUDA_VISIBLE_DEVICES=0 python -m experiments.qvf_paper_benchmark.image_study collection --model spatial --seed 0
  python -m experiments.qvf_paper_benchmark.image_study collection --model qvf --seed 0 --smoke   # CPU, tiny, synthetic
"""
import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F

from . import common as C
from . import models as M


def recipe(args):
    r = dict(C.PAPER_RECIPE)
    if args.epochs is not None:
        r['epochs'] = args.epochs
    if args.smoke:
        r['epochs'] = min(r['epochs'], 3)
    return r


def collection_images(args, device, count=50):
    if args.smoke:
        return C.synthetic_images(min(count, 4), 32, args.seed).reshape(-1, 1024, 3).to(device), list(range(min(count, 4)))
    imgs, idx = C.cifar_dogs('train', 0, count)
    return imgs.reshape(len(imgs), -1, 3).to(device), idx


def checkpoint_path(name, seed, smoke):
    return C.run_dir('smoke' if smoke else '', 'collection') / f'{name}_seed{seed}.pt'


def load_collection(name, seed, smoke, device):
    path = checkpoint_path(name, seed, smoke)
    if not path.exists():
        raise SystemExit(f'Run the collection experiment first: {path} is missing')
    ck = torch.load(path, map_location=device)
    model = M.build(name, seed).to(device)
    model.load_state_dict(ck['model'])
    return model, ck['codes'].to(device), ck


def evaluate_full(model, codes, pixels, coords, size=32):
    pred = C.render(model, codes, coords)
    return pred, {**C.psnr_per_image(pred, pixels), 'edge_mse': C.edge_mse(pred, pixels, size),
                  'fraction_outside_rgb': ((pred < 0) | (pred > 1)).float().mean().item()}


def save_grid(path, rows, size):
    """rows: list of (n, P, 3) tensors -> one PNG (each tensor one row)."""
    import torchvision
    imgs = torch.cat([r.reshape(len(r), size, size, 3) for r in rows]).clamp(0, 1).permute(0, 3, 1, 2).cpu()
    torchvision.utils.save_image(imgs, path, nrow=len(rows[0]), padding=1)


# ------------------------------------------------------------------------------ Table 3
def cmd_collection(args, device):
    out = C.run_dir('smoke' if args.smoke else '', 'collection')
    result_path = out / f'{args.model}_seed{args.seed}.json'
    if C.done(result_path):
        print('exists, skipping:', result_path); return
    pixels, idx = collection_images(args, device)
    coords = C.pixel_coordinates(32, 32, device)
    model = M.build(args.model, args.seed).to(device)
    print(args.model, M.describe(model))
    codes, info = C.fit_collection(model, pixels, coords, recipe(args), args.seed, M.max_rows(args.model))
    pred, metrics = evaluate_full(model, codes.detach(), pixels, coords)
    torch.save({'model': model.state_dict(), 'codes': codes.detach().cpu(), 'dataset_indices': idx}, checkpoint_path(args.model, args.seed, args.smoke))
    save_grid(out / f'{args.model}_seed{args.seed}.png', [pixels[:10], pred[:10]], 32)
    C.write_json(result_path, {'experiment': 'collection (QVF paper Table 3)', 'model': args.model, 'label': M.LABELS[args.model],
                               'seed': args.seed, 'recipe': recipe(args), 'dataset_indices': idx, **M.describe(model),
                               **metrics, **info, 'source_sha256': C.source_hashes(), 'smoke': args.smoke})
    print(f'{args.model} seed {args.seed}: PSNR {metrics["psnr_db"]:.2f} dB')


# ------------------------------------------------------------------------------ Table 2
def cmd_single(args, device):
    out = C.run_dir('smoke' if args.smoke else '', 'single')
    result_path = out / f'{args.model}_seed{args.seed}.json'
    if C.done(result_path):
        print('exists, skipping:', result_path); return
    pixels, idx = collection_images(args, device, count=args.images)
    coords = C.pixel_coordinates(32, 32, device)
    r = dict(recipe(args), batch_images=1)
    per_image = []
    for i in range(len(pixels)):
        model = M.build(args.model, args.seed).to(device)
        codes, info = C.fit_collection(model, pixels[i:i + 1], coords, r, args.seed * 1000 + i, M.max_rows(args.model),
                                       log=lambda *_: None)
        _, metrics = evaluate_full(model, codes.detach(), pixels[i:i + 1], coords)
        per_image.append(metrics['psnr_db'])
        print(f'  image {i}: {metrics["psnr_db"]:.2f} dB')
    psnr = np.array(per_image)
    C.write_json(result_path, {'experiment': 'single images (QVF paper Table 2)', 'model': args.model, 'seed': args.seed,
                               'recipe': r, 'dataset_indices': idx, 'psnr_db': float(psnr.mean()),
                               'psnr_std_over_images': float(psnr.std(ddof=1)) if len(psnr) > 1 else 0.0,
                               'per_image_psnr_db': psnr.tolist(), 'source_sha256': C.source_hashes(), 'smoke': args.smoke})


# ------------------------------------------------------------------------------ App. E
def masks(kind, seed, size=32):
    P = size * size
    if kind == 'random_half':
        perm = torch.randperm(P, generator=torch.Generator().manual_seed(1234 + seed))
        return perm[:P // 2].sort().values, perm[P // 2:].sort().values
    if kind == 'right_half':
        col = torch.arange(P) % size
        return torch.nonzero(col < size // 2).flatten(), torch.nonzero(col >= size // 2).flatten()
    raise ValueError(kind)


def cmd_inpaint(args, device):
    out = C.run_dir('smoke' if args.smoke else '', 'inpaint')
    result_path = out / f'{args.model}_seed{args.seed}.json'
    if C.done(result_path):
        print('exists, skipping:', result_path); return
    model, _, ck = load_collection(args.model, args.seed, args.smoke, device)
    coords = C.pixel_coordinates(32, 32, device)
    sets = {'training_images': collection_images(args, device)[0]}
    if not args.smoke:
        test, test_idx = C.cifar_dogs('test', 0, 32)
        sets['new_test_images'] = test.reshape(len(test), -1, 3).to(device)
        test_indices = test_idx
    steps = 20 if args.smoke else args.code_steps
    result = {'experiment': 'inpainting (QVF paper App. E)', 'model': args.model, 'seed': args.seed,
              'code_steps': steps, 'code_lr': args.code_lr, 'code_penalty': C.PAPER_RECIPE['code_penalty']}
    for set_name, pixels in sets.items():
        for kind in ('random_half', 'right_half'):
            visible, hidden = masks(kind, args.seed)
            codes = C.fit_codes(model, pixels, coords, visible, steps, args.code_lr, C.PAPER_RECIPE['code_penalty'],
                                seed=args.seed + 555, max_rows=M.max_rows(args.model))
            pred = C.render(model, codes, coords)
            hid = hidden.to(device)
            result[f'{set_name}/{kind}'] = {'hidden_pixels': C.psnr_per_image(pred, pixels, hid),
                                            'hidden_edge_mse': C.edge_mse(pred, pixels, 32, hid),
                                            'whole_image': C.psnr_per_image(pred, pixels)['psnr_db']}
            shown = pixels.clone(); shown[:, hid] = 0.5
            save_grid(out / f'{args.model}_seed{args.seed}_{set_name}_{kind}.png', [pixels[:8], shown[:8], pred[:8]], 32)
            print(f'{set_name} {kind}: hidden-pixel PSNR {result[f"{set_name}/{kind}"]["hidden_pixels"]["psnr_db"]:.2f}')
    if not args.smoke:
        result['test_dataset_indices'] = test_indices
    result['source_sha256'] = C.source_hashes(); result['smoke'] = args.smoke
    C.write_json(result_path, result)


# ------------------------------------------------------------------------------ out-of-distribution
OOD_CLASSES = ('dog', 'cat', 'horse', 'deer', 'automobile', 'ship')


def cmd_ood(args, device):
    """Same frozen-model completion as inpainting (random half of the pixels visible), on 32 official
    test images per class. 'dog' is the in-distribution reference; the others were never seen."""
    out = C.run_dir('smoke' if args.smoke else '', 'ood')
    result_path = out / f'{args.model}_seed{args.seed}.json'
    if C.done(result_path):
        print('exists, skipping:', result_path); return
    model, _, _ = load_collection(args.model, args.seed, args.smoke, device)
    coords = C.pixel_coordinates(32, 32, device)
    visible, hidden = masks('random_half', args.seed)
    hid = hidden.to(device)
    steps = 20 if args.smoke else args.code_steps
    result = {'experiment': 'out-of-distribution completion (extra)', 'model': args.model, 'seed': args.seed,
              'trained_on': '50 CIFAR-10 training dogs (collection experiment)', 'mask': 'random half visible',
              'code_steps': steps, 'code_lr': args.code_lr, 'classes': {}}
    for name in (OOD_CLASSES[:2] if args.smoke else OOD_CLASSES):
        if args.smoke:
            imgs, idx = C.synthetic_images(3, 32, 100 + len(result['classes'])), list(range(3))
        else:
            imgs, idx = C.cifar_dogs('test', 0, 32, cls=C.CIFAR_CLASSES[name])
        pixels = imgs.reshape(len(imgs), -1, 3).to(device)
        codes = C.fit_codes(model, pixels, coords, visible, steps, args.code_lr, C.PAPER_RECIPE['code_penalty'],
                            seed=args.seed + 777, max_rows=M.max_rows(args.model))
        pred = C.render(model, codes, coords)
        result['classes'][name] = {'hidden_pixels': C.psnr_per_image(pred, pixels, hid),
                                   'hidden_edge_mse': C.edge_mse(pred, pixels, 32, hid), 'dataset_indices': idx}
        print(f'{name}: hidden-pixel PSNR {result["classes"][name]["hidden_pixels"]["psnr_db"]:.2f}')
    ref = result['classes']['dog']['hidden_pixels']['psnr_db'] if 'dog' in result['classes'] else None
    result['drop_vs_dog_db'] = {k: v['hidden_pixels']['psnr_db'] - ref for k, v in result['classes'].items()} if ref else {}
    result['source_sha256'] = C.source_hashes(); result['smoke'] = args.smoke
    C.write_json(result_path, result)


# ------------------------------------------------------------------------------ Sec. 5.4
def cmd_interpolate(args, device):
    out = C.run_dir('smoke' if args.smoke else '', 'interpolate')
    model, codes, _ = load_collection(args.model, args.seed, args.smoke, device)
    coords = C.pixel_coordinates(32, 32, device)
    alphas = torch.linspace(0, 1, 7, device=device)
    rows = []
    for a, b in ((0, 1), (2, 3)) if len(codes) >= 4 else ((0, 1),):
        z = (1 - alphas[:, None]) * codes[a] + alphas[:, None] * codes[b]
        rows.append(C.render(model, z, coords))
    save_grid(out / f'{args.model}_seed{args.seed}.png', rows, 32)
    print('saved', out / f'{args.model}_seed{args.seed}.png')


# ------------------------------------------------------------------------------ App. C
def cmd_noise(args, device):
    out = C.run_dir('smoke' if args.smoke else '', 'noise')
    result_path = out / f'{args.model}_seed{args.seed}.json'
    if C.done(result_path):
        print('exists, skipping:', result_path); return
    model, codes, _ = load_collection(args.model, args.seed, args.smoke, device)
    params = model.quantum_parameters()
    if not params:
        raise SystemExit(f'{args.model} has no circuit parameters to perturb')
    pixels, _ = collection_images(args, device)
    coords = C.pixel_coordinates(32, 32, device)
    clean = [p.detach().clone() for p in params]
    result = {'experiment': 'gate-angle noise (QVF paper App. C, Table 4)', 'model': args.model, 'seed': args.seed,
              'noise_model': 'angle + N(0, sigma^2) on every trainable circuit angle (paper-style)', 'repeats': args.repeats}
    for sigma in (0.0, 0.01, 0.05, 0.1):
        scores = []
        for rep in range(args.repeats if sigma > 0 else 1):
            g = torch.Generator().manual_seed(10_000 * rep + int(sigma * 1000))
            with torch.no_grad():
                for p, c in zip(params, clean):
                    p.copy_(c + sigma * torch.randn(c.shape, generator=g).to(c))
            scores.append(evaluate_full(model, codes, pixels, coords)[1]['psnr_db'])
        result[f'sigma_{sigma}'] = {'psnr_db': float(np.mean(scores)), 'psnr_std_over_repeats': float(np.std(scores))}
        print(f'sigma {sigma}: {np.mean(scores):.2f} dB')
    with torch.no_grad():
        for p, c in zip(params, clean):
            p.copy_(c)
    result['source_sha256'] = C.source_hashes()
    C.write_json(result_path, result)


# ------------------------------------------------------------------------------ App. D
def cmd_shots(args, device):
    out = C.run_dir('smoke' if args.smoke else '', 'shots')
    result_path = out / f'{args.model}_seed{args.seed}.json'
    if C.done(result_path):
        print('exists, skipping:', result_path); return
    model, codes, _ = load_collection(args.model, args.seed, args.smoke, device)
    if not hasattr(model, 'probabilities') or getattr(model, 'quantum', True) is False:
        raise SystemExit(f'{args.model} has no quantum measurement to sample')
    pixels, _ = collection_images(args, device)
    n_img = min(len(pixels), 10)
    pixels, codes = pixels[:n_img], codes[:n_img]
    coords = C.pixel_coordinates(32, 32, device)
    result = {'experiment': 'finite shots (QVF paper App. D)', 'model': args.model, 'seed': args.seed,
              'images': n_img, 'shots_are': 'per pixel query'}
    previews = []
    with torch.no_grad():
        model.eval()
        probs = torch.cat([model.probabilities(codes[i:i + 1], coords) for i in range(n_img)])  # (n*P, D)
        exact = model.readout(probs).reshape(n_img, -1, 3)
        result['exact'] = C.psnr_per_image(exact, pixels)['psnr_db']
        for shots in (100, 1000, 10000):
            g = torch.Generator(device=probs.device).manual_seed(shots + args.seed)
            est = []
            for chunk in probs.clamp_min(0).split(4096):
                samples = torch.multinomial(chunk, shots, replacement=True, generator=g)
                counts = torch.zeros_like(chunk).scatter_add_(1, samples, torch.ones_like(samples, dtype=chunk.dtype))
                est.append(model.readout(counts / shots))
            rgb = torch.cat(est).reshape(n_img, -1, 3)
            result[f'shots_{shots}'] = C.psnr_per_image(rgb, pixels)['psnr_db']
            previews.append(rgb[:6])
            print(f'{shots} shots: {result[f"shots_{shots}"]:.2f} dB (exact {result["exact"]:.2f})')
    save_grid(out / f'{args.model}_seed{args.seed}.png', previews + [exact[:6], pixels[:6]], 32)
    result['source_sha256'] = C.source_hashes()
    C.write_json(result_path, result)


# ------------------------------------------------------------------------------ super-resolution
def cmd_superres(args, device):
    out = C.run_dir('smoke' if args.smoke else '', 'superres')
    result_path = out / f'{args.model}_seed{args.seed}.json'
    if C.done(result_path):
        print('exists, skipping:', result_path); return
    low_size, high_size = (16, 64) if args.smoke else (64, 256)
    if args.smoke:
        high = C.synthetic_images(3, high_size, args.seed)
    else:
        high = C.stanford_dogs('train', args.images)
    low = C.area_downsample(high, high_size // low_size)
    lo = low.reshape(len(low), -1, 3).to(device)
    hi = high.reshape(len(high), -1, 3).to(device)
    lo_coords = C.pixel_coordinates(low_size, low_size, device, centered=True)
    hi_coords = C.pixel_coordinates(high_size, high_size, device, centered=True)
    model = M.build(args.model, args.seed, size=low_size).to(device)
    codes, info = C.fit_collection(model, lo, lo_coords, recipe(args), args.seed, M.max_rows(args.model))
    fit = C.render(model, codes.detach(), lo_coords)
    up = C.render(model, codes.detach(), hi_coords)
    bicubic = F.interpolate(low.permute(0, 3, 1, 2), size=high_size, mode='bicubic', align_corners=False)
    bicubic = bicubic.permute(0, 2, 3, 1).reshape(len(low), -1, 3).to(device)
    result = {'experiment': f'super-resolution {low_size}->{high_size} (extra application)', 'model': args.model,
              'seed': args.seed, 'images': len(high), 'recipe': recipe(args), **M.describe(model), **info,
              'fit_low_res': C.psnr_per_image(fit, lo)['psnr_db'],
              'model_high_res': C.psnr_per_image(up, hi), 'model_high_res_edge_mse': C.edge_mse(up, hi, high_size),
              'bicubic_high_res': C.psnr_per_image(bicubic, hi)['psnr_db'],
              'bicubic_high_res_edge_mse': C.edge_mse(bicubic, hi, high_size),
              'coordinates': 'pixel centres at both resolutions', 'source_sha256': C.source_hashes(), 'smoke': args.smoke}
    import torchvision
    k = min(4, len(high))
    grid = torch.cat([F.interpolate(low[:k].permute(0, 3, 1, 2), size=high_size, mode='nearest'),
                      bicubic[:k].reshape(k, high_size, high_size, 3).permute(0, 3, 1, 2).cpu(),
                      up[:k].reshape(k, high_size, high_size, 3).permute(0, 3, 1, 2).cpu(),
                      high[:k].permute(0, 3, 1, 2)]).clamp(0, 1)
    torchvision.utils.save_image(grid, out / f'{args.model}_seed{args.seed}.png', nrow=k, padding=2)
    C.write_json(result_path, result)
    print(f'{args.model}: {high_size}px PSNR {result["model_high_res"]["psnr_db"]:.2f} dB (bicubic {result["bicubic_high_res"]:.2f})')


COMMANDS = {'collection': cmd_collection, 'single': cmd_single, 'inpaint': cmd_inpaint, 'interpolate': cmd_interpolate,
            'noise': cmd_noise, 'shots': cmd_shots, 'superres': cmd_superres, 'ood': cmd_ood}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=COMMANDS)
    p.add_argument('--model', choices=M.NAMES, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=None, help='override the paper\'s 5,000 epochs (report it if you do)')
    p.add_argument('--images', type=int, default=None, help='single: images fitted one by one (default 10); superres: default 50')
    p.add_argument('--code-steps', type=int, default=2000)
    p.add_argument('--code-lr', type=float, default=1e-3)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--smoke', action='store_true', help='tiny synthetic run on CPU to check the code path')
    args = p.parse_args()
    if args.images is None:
        args.images = 10 if args.command == 'single' else 50
    if args.smoke:
        args.images = min(args.images, 2)
    device = torch.device('cpu') if args.smoke else C.device_from_env()
    torch.manual_seed(args.seed)
    COMMANDS[args.command](args, device)


if __name__ == '__main__':
    main()
