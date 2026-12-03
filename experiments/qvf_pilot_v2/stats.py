"""Full statistics for a pilot v2 output folder (NumPy only; no PyTorch needed).

  python -m experiments.qvf_pilot_v2.stats --output experiments/qvf_pilot_v2/results_v2

Writes STATS.md, stats_descriptive.csv, stats_contrasts.csv and stats_image_level.csv next to the
results. Seed-level statistics (n = 3 paired seeds) are primary. Image-level statistics use the same
32 test images in every seed (differences averaged over seeds per image, n = 32); they describe
consistency across images, not across training runs, and must not be read as more seeds.
"""
import argparse
import csv
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

MODELS = ('quantum', 'no_entanglement', 'classical_twin',
          'superposition', 'superposition_no_interference', 'superposition_dephased')
PRIMARY = [('quantum', 'no_entanglement'), ('quantum', 'classical_twin'), ('superposition', 'superposition_dephased'),
           ('superposition', 'superposition_no_interference'), ('superposition', 'quantum')]
# metric key -> (label, getter, higher_is_better)
METRICS = {
    'completion_psnr_db': ('Completion PSNR, hidden pixels (dB)', lambda r: r['completion_hidden_pixels']['psnr_db_mean'], True),
    'completion_edge_mse': ('Completion edge MSE, hidden pixels', lambda r: r['completion_hidden_pixels']['edge_mse_mean'], False),
    'completion_mse': ('Completion MSE, hidden pixels', lambda r: r['completion_hidden_pixels']['mse_mean'], False),
    'whole_image_psnr_db': ('Completion PSNR, whole image (dB)', lambda r: r['completion_whole_image']['psnr_db_mean'], True),
    'train_probe_psnr_db': ('Training-image PSNR, 64-image probe (dB)', lambda r: r['train_probe']['psnr_db_mean'], True),
    'train_probe_edge_mse': ('Training-image edge MSE', lambda r: r['train_probe']['edge_mse_mean'], False),
    'train_minutes': ('Training time (min)', lambda r: r['train_seconds'] / 60, False),
}
PER_IMAGE = {'completion_psnr_db': ('completion_hidden_pixels', 'per_image_psnr_db'),
             'completion_edge_mse': ('completion_hidden_pixels', 'per_image_edge_mse')}


# ---------------------------------------------------------------- small exact distributions (no SciPy)
def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300); h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d; c = 1 + aa / c
        d = 1 / (d if abs(d) > 1e-300 else 1e-300); c = c if abs(c) > 1e-300 else 1e-300; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d; c = 1 + aa / c
        d = 1 / (d if abs(d) > 1e-300 else 1e-300); c = c if abs(c) > 1e-300 else 1e-300
        delta = d * c; h *= delta
        if abs(delta - 1) < 1e-14:
            break
    return h


def betainc(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbeta) * _betacf(a, b, x) / a
    return 1 - math.exp(lbeta) * _betacf(b, a, 1 - x) / b


def t_two_sided_p(t, df):
    if not math.isfinite(t):
        return 0.0
    return betainc(df / 2, 0.5, df / (df + t * t))


def t_crit(df, alpha=0.05):
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_two_sided_p(mid, df) > alpha: lo = mid
        else: hi = mid
    return (lo + hi) / 2


def sign_test_p(k, n):
    """Exact two-sided binomial sign test (ties excluded beforehand)."""
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvals):
    order = np.argsort(pvals); out = [0.0] * len(pvals); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i])); out[i] = running
    return out


def paired(d):
    d = np.asarray(d, float); n = len(d); m = d.mean()
    sd = d.std(ddof=1) if n > 1 else float('nan'); se = sd / math.sqrt(n)
    tc = t_crit(n - 1); t = m / se if se > 0 else float('inf')
    return {'n': n, 'mean': m, 'sd': sd, 'se': se, 'ci95_low': m - tc * se, 'ci95_high': m + tc * se,
            't': t, 'p_t_two_sided': t_two_sided_p(t, n - 1), 'cohens_dz': m / sd if sd > 0 else float('inf'),
            'n_positive': int((d > 0).sum()), 'n_negative': int((d < 0).sum()),
            'p_sign_two_sided': sign_test_p(int((d > 0).sum()), int((d != 0).sum()))}


def bootstrap_ci(x, reps=20000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x, float)
    means = x[rng.integers(0, len(x), size=(reps, len(x)))].mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    out = ap.parse_args(argv).output.resolve()
    R = {}
    for f in sorted((out / 'runs').glob('*_seed*/result.json')):
        r = json.loads(f.read_text()); R[(r['model'], r['seed'])] = r
    seeds = sorted({s for _, s in R})
    models = [m for m in MODELS if all((m, s) in R for s in seeds)]
    missing = [(m, s) for m in MODELS for s in seeds if (m, s) not in R]

    # ---- descriptive
    desc = []
    for m in models:
        for key, (label, get, _) in METRICS.items():
            v = np.array([get(R[(m, s)]) for s in seeds])
            row = {'model': m, 'metric': key, **{f'seed{s}': x for s, x in zip(seeds, v)}, 'mean': v.mean(),
                   'sd': v.std(ddof=1), 'se': v.std(ddof=1) / math.sqrt(len(v)), 'min': v.min(), 'max': v.max()}
            if key in PER_IMAGE:
                a, b = PER_IMAGE[key]
                allimg = np.concatenate([R[(m, s)][a][b] for s in seeds])
                row.update({'per_image_mean': allimg.mean(), 'per_image_median': float(np.median(allimg)),
                            'per_image_sd': allimg.std(ddof=1), 'per_image_q25': float(np.quantile(allimg, .25)),
                            'per_image_q75': float(np.quantile(allimg, .75))})
            desc.append(row)
    params = {m: (R[(m, seeds[0])]['qubits'], R[(m, seeds[0])]['total_parameters'], R[(m, seeds[0])]['circuit_or_head_parameters'])
              for m in models}

    # ---- seed-level contrasts, every pair and every metric
    cons = []
    for a, b in list(PRIMARY) + [p for p in combinations(models, 2) if p not in PRIMARY and p[::-1] not in PRIMARY]:
        if a not in models or b not in models:
            continue
        for key, (label, get, hib) in METRICS.items():
            d = [get(R[(a, s)]) - get(R[(b, s)]) for s in seeds]
            st = paired(d)
            better = st['n_positive'] if hib else st['n_negative']
            cons.append({'A': a, 'B': b, 'primary': (a, b) in PRIMARY, 'metric': key, 'higher_is_better': hib,
                         **{f'diff_seed{s}': x for s, x in zip(seeds, d)}, **st, 'seeds_A_better': better})
    prim_p = [c['p_t_two_sided'] for c in cons if c['primary'] and c['metric'] == 'completion_psnr_db']
    for c, p in zip([c for c in cons if c['primary'] and c['metric'] == 'completion_psnr_db'], holm(prim_p)):
        c['p_t_holm_primary'] = p

    # ---- image-level (same 32 test images in every seed)
    imgs = []
    for a, b in PRIMARY:
        for key, (sub, field) in PER_IMAGE.items():
            hib = METRICS[key][2]
            per_seed = np.array([np.array(R[(a, s)][sub][field]) - np.array(R[(b, s)][sub][field]) for s in seeds])
            d = per_seed.mean(0)                                  # per image, averaged over seeds
            st = paired(d); lo, hi = bootstrap_ci(d)
            wins = [int(((x > 0) if hib else (x < 0)).sum()) for x in per_seed]
            imgs.append({'A': a, 'B': b, 'metric': key, 'n_images': len(d), 'mean_diff': st['mean'],
                         'bootstrap_ci95_low': lo, 'bootstrap_ci95_high': hi, 'p_t_images': st['p_t_two_sided'],
                         'images_A_better': int(((d > 0) if hib else (d < 0)).sum()),
                         'p_sign_images': sign_test_p(int((d > 0).sum()), int((d != 0).sum())),
                         **{f'images_A_better_seed{s}': w for s, w in zip(seeds, wins)}})
    ip = [r['p_t_images'] for r in imgs if r['metric'] == 'completion_psnr_db']
    for r, p in zip([r for r in imgs if r['metric'] == 'completion_psnr_db'], holm(ip)):
        r['p_t_images_holm'] = p

    # ---- files
    def write(name, rows):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / name, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
            w.writerows([{k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    write('stats_descriptive.csv', desc); write('stats_contrasts.csv', cons); write('stats_image_level.csv', imgs)

    f4 = lambda x: f'{x:.4f}'
    L = ['# Pilot v2: full statistics', '',
         f'Source: `runs/*/result.json` ({len(R)} runs; models: {len(models)}; seeds: {seeds}). '
         'Generated by `stats.py`; full-precision values are in the CSV files next to this report.', '']
    if missing:
        L += [f'Missing runs: {missing}', '']
    L += ['## Design and how to read the tests', '',
          '- **Seed-level (primary):** 3 paired training seeds. Each seed trains every model on identical images, pixels,',
          '  codes and evaluation streams, so differences are paired by seed. Paired t-test (df = 2), 95% t interval,',
          '  Cohen\'s dz, and an exact sign test. With n = 3 the smallest possible sign-test p is 0.25, and t intervals',
          '  are wide; we therefore call an effect *supported* only when its sign is the same in all seeds and across',
          '  related metrics, as fixed in the protocol before the runs.',
          '- **Image-level (secondary):** the same 32 test images are used in every seed. For each image the A − B',
          '  difference is averaged over seeds; we report the mean, a bootstrap 95% interval over images, a paired t-test',
          '  (df = 31) and a sign test over images. This shows whether an effect is broad across images. It does not',
          '  add training replicates.',
          '- **Multiple comparisons:** Holm-adjusted p-values are given for the five pre-specified primary contrasts',
          '  on completion PSNR (seed-level and image-level separately).', '',
          '## Models', '', '| Model | Qubits | Total parameters | Circuit / head parameters |', '|---|---|---|---|']
    L += [f'| {m} | {q} | {t:,} | {c} |' for m, (q, t, c) in params.items()]
    L += ['', '## Descriptive statistics (per seed, mean ± SD over seeds)', '']
    for key, (label, _, hib) in METRICS.items():
        L += [f'**{label}** ({"higher" if hib else "lower"} is better)', '',
              '| Model | ' + ' | '.join(f'Seed {s}' for s in seeds) + ' | Mean | SD | SE | Min | Max |',
              '|---' * (len(seeds) + 6) + '|']
        for r in [r for r in desc if r['metric'] == key]:
            d = 4 if 'psnr' in key or 'minutes' in key else 7
            L.append(f'| {r["model"]} | ' + ' | '.join(f'{r[f"seed{s}"]:.{d}f}' for s in seeds) +
                     f' | {r["mean"]:.{d}f} | {r["sd"]:.{d}f} | {r["se"]:.{d}f} | {r["min"]:.{d}f} | {r["max"]:.{d}f} |')
        L.append('')
    L += ['**Per-image distribution of completion PSNR** (32 images × 3 seeds = 96 values per model)', '',
          '| Model | Mean | Median | SD | Q25 | Q75 |', '|---|---|---|---|---|---|']
    L += [f'| {r["model"]} | {r["per_image_mean"]:.3f} | {r["per_image_median"]:.3f} | {r["per_image_sd"]:.3f} | '
          f'{r["per_image_q25"]:.3f} | {r["per_image_q75"]:.3f} |' for r in desc if r['metric'] == 'completion_psnr_db']
    L += ['', '## Primary contrasts: seed level', '']
    for key in METRICS:
        label, _, hib = METRICS[key]
        rows = [c for c in cons if c['primary'] and c['metric'] == key]
        L += [f'**{label}**, A − B ({"positive" if hib else "negative"} favours A)', '',
              '| A − B | ' + ' | '.join(f'Seed {s}' for s in seeds) + ' | Mean | 95% CI | p (t) | ' +
              ('p Holm | ' if key == 'completion_psnr_db' else '') + 'dz | A better in |',
              '|---' * (len(seeds) + 6 + (key == 'completion_psnr_db')) + '|']
        d = 4 if 'psnr' in key or 'minutes' in key else 7
        for c in rows:
            L.append(f'| {c["A"]} − {c["B"]} | ' + ' | '.join(f'{c[f"diff_seed{s}"]:+.{d}f}' for s in seeds) +
                     f' | {c["mean"]:+.{d}f} | [{c["ci95_low"]:+.{d}f}, {c["ci95_high"]:+.{d}f}] | {c["p_t_two_sided"]:.3f} | ' +
                     (f'{c["p_t_holm_primary"]:.3f} | ' if key == 'completion_psnr_db' else '') +
                     f'{c["cohens_dz"]:+.2f} | {c["seeds_A_better"]}/{len(seeds)} |')
        L.append('')
    L += ['## Primary contrasts: image level (32 shared test images, differences averaged over seeds)', '',
          '| A − B | Metric | Mean diff | Bootstrap 95% CI | p (t, df=31) | p Holm | Images A better | Per seed | p (sign) |',
          '|---|---|---|---|---|---|---|---|---|']
    for r in imgs:
        d = 4 if 'psnr' in r['metric'] else 7
        L.append(f'| {r["A"]} − {r["B"]} | {r["metric"]} | {r["mean_diff"]:+.{d}f} | [{r["bootstrap_ci95_low"]:+.{d}f}, '
                 f'{r["bootstrap_ci95_high"]:+.{d}f}] | {r["p_t_images"]:.2e} | ' +
                 (f'{r["p_t_images_holm"]:.2e}' if 'p_t_images_holm' in r else '–') +
                 f' | {r["images_A_better"]}/{r["n_images"]} | ' +
                 ', '.join(str(r[f'images_A_better_seed{s}']) for s in seeds) + f' | {r["p_sign_images"]:.2e} |')
    L += ['', '## All pairwise contrasts on completion PSNR (seed level)', '',
          '| A − B | ' + ' | '.join(f'Seed {s}' for s in seeds) + ' | Mean | 95% CI | p (t) | A better in |',
          '|---' * (len(seeds) + 5) + '|']
    for c in [c for c in cons if c['metric'] == 'completion_psnr_db']:
        L.append(f'| {c["A"]} − {c["B"]} | ' + ' | '.join(f'{c[f"diff_seed{s}"]:+.4f}' for s in seeds) +
                 f' | {c["mean"]:+.4f} | [{c["ci95_low"]:+.3f}, {c["ci95_high"]:+.3f}] | {c["p_t_two_sided"]:.3f} | {c["seeds_A_better"]}/{len(seeds)} |')
    L += ['', 'All metrics for all pairs: `stats_contrasts.csv`. Descriptives: `stats_descriptive.csv`. '
          'Image level: `stats_image_level.csv`.']
    (out / 'STATS.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
