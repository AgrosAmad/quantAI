"""Train and evaluate pilot v2 runs. Resumable: checkpoints every 500 steps; restarting the same
command continues where it stopped. Finished runs are skipped; failed runs are recorded, never hidden.

  python -m qvf_pilot_v2.run --output OUT                       # every model, seeds 0 1 2
  python -m qvf_pilot_v2.run --output OUT --models quantum --seeds 0
  python -m qvf_pilot_v2.run --output OUT --max-hours 11        # stop cleanly before a session limit
  python -m qvf_pilot_v2.run --output OUT_SMOKE --smoke         # tiny synthetic CPU check (never a result)
"""
import argparse
import json
import math
import time
import traceback
from pathlib import Path

import torch

from . import protocol as P
from . import models as M

CHUNK = {'superposition_dephased': 8}       # images per backward pass in completion (memory only)


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + '\n')
    tmp.replace(path)


def prepare_output(out, p):
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'protocol.json'
    record = {'protocol': p, 'protocol_sha256': P.protocol_hash(p)}
    if path.exists():
        old = json.loads(path.read_text())
        if old['protocol_sha256'] != record['protocol_sha256']:
            raise SystemExit(f'{path} was written under a different protocol; use a new output folder '
                             'instead of mixing protocols.')
    else:
        write_json(path, record)


# ------------------------------------------------------------------ metrics (float64, unclipped)
def per_image_mse(pred, target, pixels=None):
    e = (pred.double() - target.double())
    if pixels is not None:
        e = e[:, pixels]
    return e.square().mean((1, 2))


def per_image_edge(pred, target, pixels=None, size=32):
    e = (pred.double() - target.double()).reshape(len(pred), size, size, 3)
    m = torch.ones(size * size, dtype=torch.bool, device=pred.device)
    if pixels is not None:
        m = torch.zeros_like(m); m[pixels] = True
    m = m.reshape(size, size)
    h = (e[:, :, 1:] - e[:, :, :-1])[:, m[:, 1:] & m[:, :-1]]
    v = (e[:, 1:] - e[:, :-1])[:, m[1:] & m[:-1]]
    return 0.5 * (h.square().mean((1, 2)) + v.square().mean((1, 2)))


def summarise(mse, edge):
    psnr = -10 * torch.log10(mse.clamp_min(1e-30))
    return {'psnr_db_mean': psnr.mean().item(), 'mse_mean': mse.mean().item(), 'edge_mse_mean': edge.mean().item(),
            'per_image_psnr_db': psnr.tolist(), 'per_image_mse': mse.tolist(), 'per_image_edge_mse': edge.tolist()}


@torch.no_grad()
def render(model, codes, coords, chunk=256):
    model.eval()
    return torch.cat([model(codes, coords[i:i + chunk]) for i in range(0, len(coords), chunk)], 1)


# ------------------------------------------------------------------ one run
def run_one(name, seed, out, p, data, device, deadline, stop_at_step=None):
    d = out / 'runs' / f'{name}_seed{seed}'
    d.mkdir(parents=True, exist_ok=True)
    if (d / 'result.json').exists():
        print(f'[{name} seed {seed}] finished earlier, skipping'); return 'done'
    if (d / 'failed.json').exists():
        print(f'[{name} seed {seed}] failed earlier (see failed.json), skipping'); return 'failed'
    train, test, coords = data
    model = M.build(name, seed).to(device)
    codes = torch.nn.Parameter(torch.randn(len(train), model.code_size, generator=P.gen(seed, 'codes'))
                               .mul_(p['code_init_std']).to(device))
    opt = torch.optim.Adam([{'params': model.parameters()}, {'params': [codes]}], lr=p['lr'])
    start, history, seconds = 0, [], 0.0
    ck = d / 'checkpoint.pt'
    if ck.exists():
        state = torch.load(ck, map_location=device, weights_only=False)   # our own file
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        with torch.no_grad():
            codes.copy_(state['codes'].to(device))
        start, history, seconds = state['step'], state['history'], state['seconds']
        frozen = json.loads((d / 'started.json').read_text())['source_sha256']
        now = P.source_hashes()
        changed = [f for f in ('protocol.py', 'models.py', 'run.py') if frozen.get(f) != now.get(f)]
        if changed:
            raise SystemExit(f'[{name} seed {seed}] code changed since this run started ({changed}); '
                             'finish it with the original code or use a new output folder.')
        print(f'[{name} seed {seed}] resuming at step {start}')
    else:
        write_json(d / 'started.json', {'model': name, 'seed': seed, **M.summary(model, name),
                                        'environment': P.environment(), 'source_sha256': P.source_hashes()})

    def save(step):
        torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'codes': codes.detach().cpu(),
                    'step': step, 'history': history, 'seconds': seconds}, d / 'checkpoint.tmp')
        (d / 'checkpoint.tmp').replace(ck)

    t0 = time.perf_counter()
    model.train()
    for step in range(start, p['steps']):
        if time.time() > deadline or step == stop_at_step:          # stop_at_step: used by tests only
            seconds += time.perf_counter() - t0; save(step)
            print(f'[{name} seed {seed}] time budget reached at step {step}; checkpoint saved'); return 'paused'
        idx = P.step_images(seed, step, len(train), p['batch_images']).to(device)
        q = P.step_pixels(seed, step, p['pixel_pairs']).to(device)
        pred = model(codes[idx], coords[q])
        err = pred - train[idx][:, q]
        pairs = err.reshape(len(err), -1, 2, 3)
        loss = err.square().mean() + p['edge_weight'] * (pairs[:, :, 1] - pairs[:, :, 0]).square().mean() \
            + p['code_penalty'] * codes[idx].norm(dim=1).mean()
        if not torch.isfinite(loss):
            write_json(d / 'failed.json', {'reason': 'non-finite loss', 'step': step, 'history': history})
            print(f'[{name} seed {seed}] FAILED: non-finite loss at step {step}'); return 'failed'
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 100 == 0 or step == p['steps'] - 1:
            history.append([step, loss.item()])
        if (step + 1) % p['checkpoint_every'] == 0:
            seconds += time.perf_counter() - t0; t0 = time.perf_counter(); save(step + 1)
            print(f'[{name} seed {seed}] step {step + 1}/{p["steps"]} loss {loss.item():.5f} ({seconds:.0f}s)')
    seconds += time.perf_counter() - t0
    save(p['steps'])
    if time.time() > deadline:
        print(f'[{name} seed {seed}] training finished; evaluation postponed (time budget)'); return 'paused'

    # ---- evaluation 1: fitted training images (probe)
    n_probe = min(p['probe_train_images'], len(train))
    fit = render(model, codes.detach()[:n_probe], coords)
    train_metrics = summarise(per_image_mse(fit, train[:n_probe]), per_image_edge(fit, train[:n_probe]))

    # ---- evaluation 2: completion of new images (frozen model, fresh codes, 256 visible pixels)
    visible, hidden = (x.to(device) for x in P.eval_mask(p['completion_visible_pixels']))
    for prm in model.parameters():
        prm.requires_grad_(False)
    model.eval()
    ecodes = torch.nn.Parameter(torch.randn(len(test), model.code_size, generator=P.gen(seed, 'eval_codes'))
                                .mul_(p['code_init_std']).to(device))
    eopt = torch.optim.Adam([ecodes], lr=p['completion_lr'])
    chunk = CHUNK.get(name, len(test))
    t1 = time.perf_counter()
    for step in range(p['completion_steps']):
        pick = torch.randint(0, len(visible), (p['completion_queries_per_step'],), generator=P.gen(seed, 'eval_queries', step))
        qq = visible[pick.to(device)]
        eopt.zero_grad(set_to_none=True)
        for i in range(0, len(test), chunk):
            c = ecodes[i:i + chunk]
            part = (model(c, coords[qq]) - test[i:i + chunk][:, qq]).square().mean() * (len(c) / len(test)) \
                + p['code_penalty'] * c.norm(dim=1).sum() / len(test)
            part.backward()
        eopt.step()
    completion_seconds = time.perf_counter() - t1
    pred = render(model, ecodes.detach(), coords)
    completion = summarise(per_image_mse(pred, test, hidden), per_image_edge(pred, test, hidden))
    whole = summarise(per_image_mse(pred, test), per_image_edge(pred, test))
    torch.save({'model': model.state_dict(), 'train_codes': codes.detach().cpu(), 'completion_codes': ecodes.detach().cpu()},
               d / 'final.pt')
    try:
        import torchvision
        show = test[:8].clone(); show[:, hidden] = 0.5
        grid = torch.cat([test[:8], show, pred[:8].clamp(0, 1)]).reshape(-1, 32, 32, 3).permute(0, 3, 1, 2).cpu()
        torchvision.utils.save_image(grid, d / 'completion.png', nrow=8, padding=1)
    except Exception as exc:                                   # figures are optional
        print('figure skipped:', exc)
    result = {'model': name, 'seed': seed, **M.summary(model, name), 'train_seconds': seconds,
              'completion_seconds': completion_seconds, 'final_loss': history[-1][1] if history else None,
              'history': history, 'train_probe': train_metrics, 'completion_hidden_pixels': completion,
              'completion_whole_image': whole,
              'suspected_training_collapse': train_metrics['psnr_db_mean'] < 14.0,
              'environment': P.environment(), 'source_sha256': P.source_hashes(), 'smoke': bool(p.get('smoke'))}
    write_json(d / 'result.json', result)                         # checkpoint.pt is kept (safe on synced drives)
    print(f'[{name} seed {seed}] DONE  completion PSNR {completion["psnr_db_mean"]:.4f} dB  '
          f'train-probe PSNR {train_metrics["psnr_db_mean"]:.4f} dB')
    return 'done'


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--output', type=Path, required=True)
    a.add_argument('--models', nargs='*', default=list(M.MODELS), choices=M.MODELS)
    a.add_argument('--seeds', nargs='*', type=int, default=None)
    a.add_argument('--data-root', type=Path, default=Path.home() / '.cache' / 'cifar10',
                   help='CIFAR-10 folder (downloaded if missing); keep it outside the output folder')
    a.add_argument('--max-hours', type=float, default=1e9)
    a.add_argument('--smoke', action='store_true')
    args = a.parse_args(argv)
    p = P.protocol(args.smoke)
    seeds = args.seeds if args.seeds is not None else ([0] if args.smoke else p['seeds'])
    device = torch.device('cpu') if args.smoke or not torch.cuda.is_available() else torch.device('cuda')
    if device.type == 'cpu' and not args.smoke:
        print('WARNING: no GPU found; this will be very slow')
    out = args.output.resolve()
    prepare_output(out, p)
    train, test, record = P.load_dogs(args.data_root, p, synthetic=args.smoke)
    data_path = out / 'data_record.json'
    if data_path.exists() and json.loads(data_path.read_text()) != record:
        raise SystemExit('The data differ from the data recorded in this output folder')
    write_json(data_path, record)
    data = (train.to(device), test.to(device), P.coordinates(32, device))
    deadline = time.time() + args.max_hours * 3600
    status = {}
    for seed in seeds:                       # seed-major order: complete matched sets first
        for name in args.models:
            try:
                status[f'{name}_seed{seed}'] = run_one(name, seed, out, p, data, device, deadline)
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:                  # record the failure, keep going with the other runs
                d = out / 'runs' / f'{name}_seed{seed}'
                d.mkdir(parents=True, exist_ok=True)
                write_json(d / 'failed.json', {'reason': repr(exc), 'traceback': traceback.format_exc()})
                print(f'[{name} seed {seed}] FAILED: {exc!r} (recorded in failed.json; delete it to retry)')
                status[f'{name}_seed{seed}'] = 'failed'
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
            if status[f'{name}_seed{seed}'] == 'paused':
                print('Stopped for the time budget. Run the same command again to continue.')
                return status
    print('ALL REQUESTED RUNS FINISHED' if all(v in ('done', 'failed') for v in status.values()) else status)
    return status


if __name__ == '__main__':
    main()
