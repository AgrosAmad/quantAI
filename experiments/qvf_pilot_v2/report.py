"""Build REPORT.md, results.csv and per_image.csv from an output folder.

  python -m qvf_pilot_v2.report --output OUT

Every run is listed, including failed or collapsed ones. Contrasts are paired by seed and use
full-precision metrics; the sign pattern across seeds is shown next to the mean.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .models import MODELS

# (A, B, question, what is held fixed)
CONTRASTS = [
    ('quantum', 'no_entanglement', 'Do the entangling CRY gates help?',
     'everything: same initial values, data, pixels and evaluation; only the CRY gates are removed'),
    ('quantum', 'classical_twin', 'Can a small classical head do the circuit\'s job?',
     'front end, its initial values, data, pixels and evaluation; the 7-qubit circuit (55 parameters) is '
     'replaced by an 8-wide LeakyReLU MLP (507 parameters)'),
    ('superposition', 'superposition_dephased', 'Does coherent interference between neighbour branches help?',
     'identical circuit, parameters and initial values; only coherence between address values is removed '
     'before and after each mixing block (cleanest interference test)'),
    ('superposition', 'superposition_no_interference', 'Does in-circuit branch mixing beat classical fusion?',
     'front end, branch circuit, data and evaluation; fusion changes from in-circuit mixing to a 14-parameter '
     'classical softmax at the end (changes the fusion mechanism too, so less clean than the dephased test)'),
    ('superposition', 'quantum', 'Does the 3x3 superposition design beat the existing spatial head?',
     'data, codes, pixels, evaluation, and the initial values of the shared front-end layers; the architecture '
     'package differs (9 vs 5 spots, 8 vs 7 qubits, last encoder layer)'),
]


def load(out):
    runs, failed, unfinished = {}, [], []
    for d in sorted((out / 'runs').glob('*_seed*')):
        name, seed = d.name.rsplit('_seed', 1)
        if (d / 'result.json').exists():
            runs[(name, int(seed))] = json.loads((d / 'result.json').read_text())
        elif (d / 'failed.json').exists():
            failed.append((name, int(seed), json.loads((d / 'failed.json').read_text())['reason']))
        else:
            unfinished.append((name, int(seed)))
    return runs, failed, unfinished


def fmt(x, d=4):
    return 'n/a' if x is None else f'{x:.{d}f}'


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument('--output', type=Path, required=True)
    args = a.parse_args(argv)
    out = args.output.resolve()
    proto = json.loads((out / 'protocol.json').read_text())
    runs, failed, unfinished = load(out)
    seeds = sorted({s for _, s in runs} | {s for _, s, _ in failed} | {s for _, s in unfinished})
    L = ['# Pilot v2 results', '', f'Protocol `{proto["protocol"]["version"]}`, sha256 `{proto["protocol_sha256"][:16]}`. '
         'Completion = frozen model, fresh codes fitted to 256 visible pixels of 32 unseen test dogs for 1,000 steps, '
         'scored on the 768 hidden pixels. PSNR is the mean of per-image PSNRs, unclipped, float64.', '']
    if any(r.get('smoke') for r in runs.values()):
        L += ['**SMOKE OUTPUT: synthetic data and a few steps. Not a scientific result.**', '']
    L += ['## Every run', '', '| Model | Seed | Completion PSNR (dB) | Completion edge MSE | Train-probe PSNR (dB) | '
          'Train min | Flags |', '|---|---|---|---|---|---|---|']
    rows = []
    for name in MODELS:
        for s in seeds:
            r = runs.get((name, s))
            if r:
                c, t = r['completion_hidden_pixels'], r['train_probe']
                flag = 'suspected training collapse' if r['suspected_training_collapse'] else ''
                L.append(f'| {name} | {s} | {fmt(c["psnr_db_mean"])} | {fmt(c["edge_mse_mean"], 7)} | '
                         f'{fmt(t["psnr_db_mean"])} | {r["train_seconds"] / 60:.1f} | {flag} |')
                rows.append({'model': name, 'seed': s, 'completion_psnr_db': c['psnr_db_mean'],
                             'completion_edge_mse': c['edge_mse_mean'], 'completion_mse': c['mse_mean'],
                             'whole_image_psnr_db': r['completion_whole_image']['psnr_db_mean'],
                             'train_probe_psnr_db': t['psnr_db_mean'], 'train_probe_edge_mse': t['edge_mse_mean'],
                             'train_seconds': r['train_seconds'], 'total_parameters': r['total_parameters'],
                             'circuit_or_head_parameters': r['circuit_or_head_parameters'], 'qubits': r['qubits'],
                             'suspected_training_collapse': r['suspected_training_collapse']})
            elif (name, s) in [(n, x) for n, x, _ in failed]:
                L.append(f'| {name} | {s} | FAILED | | | | {[w for n, x, w in failed if (n, x) == (name, s)][0]} |')
            else:
                L.append(f'| {name} | {s} | pending | | | | |')
    L += ['', '## Contrasts (A − B, paired by seed)', '',
          '| Question | A − B | Completion PSNR diff per seed (dB) | Mean | Positive in | Edge MSE diff mean |',
          '|---|---|---|---|---|---|']
    for A, B, q, fixed in CONTRASTS:
        common = [s for s in seeds if (A, s) in runs and (B, s) in runs]
        if not common:
            L.append(f'| {q} | {A} − {B} | pending | | | |'); continue
        d = [runs[(A, s)]['completion_hidden_pixels']['psnr_db_mean'] - runs[(B, s)]['completion_hidden_pixels']['psnr_db_mean'] for s in common]
        e = [runs[(A, s)]['completion_hidden_pixels']['edge_mse_mean'] - runs[(B, s)]['completion_hidden_pixels']['edge_mse_mean'] for s in common]
        L.append(f'| {q} | {A} − {B} | {", ".join(f"{x:+.4f}" for x in d)} | {np.mean(d):+.4f} | '
                 f'{sum(x > 0 for x in d)}/{len(d)} seeds | {np.mean(e):+.2e} |')
    L += ['', 'What is held fixed in each contrast:', '']
    L += [f'- **{A} vs {B}:** {fixed}' for A, B, _, fixed in CONTRASTS]
    L += ['', 'Reading rule: with three seeds, call an effect supported only if it has the same sign in every seed '
          'and is clearly larger than the seed-to-seed spread; otherwise report it as inconclusive. '
          'Lower edge MSE is better (a negative edge difference favours A).', '']
    if failed or unfinished:
        L += ['## Failed or unfinished runs', '']
        L += [f'- {n} seed {s}: FAILED ({w})' for n, s, w in failed]
        L += [f'- {n} seed {s}: unfinished (checkpoint present; rerun to resume)' for n, s in unfinished]
        L.append('')
    (out / 'REPORT.md').write_text('\n'.join(L) + '\n')
    if rows:
        with open(out / 'results.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        with open(out / 'per_image.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['model', 'seed', 'split', 'image', 'psnr_db', 'mse', 'edge_mse'])
            for (name, s), r in sorted(runs.items()):
                for split, key in (('completion_hidden', 'completion_hidden_pixels'), ('train_probe', 'train_probe')):
                    m = r[key]
                    for i, (pp, mm, ee) in enumerate(zip(m['per_image_psnr_db'], m['per_image_mse'], m['per_image_edge_mse'])):
                        w.writerow([name, s, split, i, repr(pp), repr(mm), repr(ee)])
    print('\n'.join(L))
    print('wrote', out / 'REPORT.md')


if __name__ == '__main__':
    main()
