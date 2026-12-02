# Pilot v2: matched controls for the spatial quantum head and the neighbour-superposition circuit

This is the corrected version of `experiments/qvf_pilot_superposition` (pilot v1), prepared
following the 27 Nov 2026 roadmap. Pilot v1 stays unchanged as historical evidence; **v2 runs
are never mixed with v1 runs.**

## What changed from v1, and why

In v1, building a model consumed numbers from the same global random stream that later chose
training images and pixels. Different models therefore saw different training samples despite
sharing a seed. v2 draws every random quantity from its own named stream, derived from
`(seed, stream name, step)`:

| Stream | Controls | Identical across |
|---|---|---|
| `init` | model parameters | models with the same parameter shapes (see below) |
| `codes` | initial training codes | all models |
| `images`, step t | the 16 images of step t | all models |
| `pixels`, step t | the 64 neighbour pairs of step t | all models |
| `eval_mask` | the 256 visible completion pixels | all models and seeds |
| `eval_codes` | initial completion codes | all models |
| `eval_queries`, step t | completion queries of step t | all models |

Models that share shapes start identically: `quantum` = `no_entanglement`;
`classical_twin` shares the whole front end with `quantum`; `superposition` =
`superposition_dephased`; `superposition_no_interference` shares everything except its fusion
head. Nothing else changes: data, architectures, recipe and evaluation are those of v1.
Because streams depend on the step, an interrupted run resumes to the same result (tested exactly on CPU;
on a GPU, floating-point summation order can differ in the last digits). A run refuses to resume if
`protocol.py`, `models.py` or `run.py` changed since it started. Any crash is written to `failed.json`
and reported; the queue continues with the other runs.

## Questions and the contrast that answers each one

| Question | Contrast | Held fixed |
|---|---|---|
| Do the entangling CRY gates help? | `quantum` vs `no_entanglement` | everything except the CRY gates |
| Can a small classical head do the circuit's job? | `quantum` vs `classical_twin` | front end, its initial values, data, evaluation |
| Does coherent interference between neighbour branches help? (cleanest) | `superposition` vs `superposition_dephased` | identical circuit and parameters; only address coherence removed around mixing |
| Does in-circuit mixing beat classical fusion? | `superposition` vs `superposition_no_interference` | as above, but the fusion mechanism also changes |
| Does the 3x3 design beat the spatial head? | `superposition` vs `quantum` | data and evaluation; architecture package differs |

The classical twin is the LeakyReLU, 8-wide head for every seed (v1 called it
`classical_twin_fixed`). With three seeds, an effect counts as supported only if it has the same
sign in every seed and exceeds the seed-to-seed spread; otherwise it is inconclusive. Failed or
collapsed runs stay in every table.

## Protocol (unchanged from v1)

CIFAR-10 dogs in official order: first 1,024 training images, first 32 test images (indices and
SHA-256 recorded in `data_record.json`). 10,000 steps; 16 images per step; 32 horizontal + 32
vertical neighbour pairs per image; one Adam optimiser (lr 1e-3) over model and codes; loss =
MSE + 0.5 edge MSE + 1e-4 mean code norm; codes N(0, 0.01). Completion: frozen model, fresh
codes, 256 visible pixels, 1,000 steps of 128 queries, scored on the 768 hidden pixels.
Metrics are float64, unclipped, per image; PSNR is the mean of per-image PSNRs. Seeds 0, 1, 2.

## Running

Tests first (CPU, about a minute; must end with `ALL TESTS PASSED`):

```bash
python -m experiments.qvf_pilot_v2.tests
```

All runs (resumable; restart the same command after any interruption):

```bash
python -m experiments.qvf_pilot_v2.run --output OUT --max-hours 11     # CIFAR goes to ~/.cache/cifar10
python -m experiments.qvf_pilot_v2.report --output OUT
```

On Colab or Kaggle use `run_pilot_v2.ipynb`, which contains this package and does the same.
Expected time on a T4 is about 3.5 hours per seed (roughly 10–11 hours in total);
`superposition_dephased` is the slowest model.

## Output folder

`protocol.json` (refuses to mix protocols), `data_record.json`, `runs/<model>_seed<k>/`
(`started.json` with environment and source hashes, `checkpoint.pt` while running, `final.pt`,
`result.json` with per-image metrics, `completion.png`, or `failed.json`), and after
`report`: `REPORT.md`, `results.csv`, `per_image.csv`. Commit the small files; keep `*.pt` out of Git.
