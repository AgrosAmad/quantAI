# QVF paper benchmark: QVF vs our spatial and superposition fields

This folder re-runs **every experiment of the QVF paper** (Wang, Theobalt, Golyanik,
arXiv:2508.10900v2) under one shared protocol, for the paper's method and for ours, and adds
one extra application (super-resolution). The goal is a fair head-to-head table for our paper.
Nothing here is assumed to win: the controls are there to tell us *why* a method wins.

## What is compared

| Name | What it is | Role |
|---|---|---|
| `qvf` | QVF, Gaussian init, ReLU, 64-value code (audited `qvf_repro` implementation) | paper method |
| `qvf_sin` | the same with sine (SIREN) activations, our reading of the paper's "+Sin" | paper method |
| `mlp` | the same trunk without the circuit (paper's "MLP+ReLU") | paper baseline |
| `qvf_code336` | QVF with a 336-value code | storage-matched control |
| **`spatial`** | Project Z `spatial_reference`: multiscale notes grids, 5 slots, 7-qubit star circuit | **ours** |
| **`attention5q`** | Project Z `attention_chain5`: grids with classical attention, 5-qubit chain circuit (strongest Z8 method) | **ours** |
| **`superposition`** | 5 content + 3 address qubits over a 3×3 neighbourhood | **ours** |
| `spatial_twin` | spatial front end, circuit replaced by a tiny classical head | ablation: "does the circuit matter?" |
| `spatial_no_entanglement` | spatial with every CRY gate removed, same parameters | ablation: "does entanglement matter?" |
| `superposition_dephased` | same circuit, address made classical (no interference) | control for "does interference matter?" |
| `qvf_sdf`, `mlp_sdf`, `spatial_sdf` | 3D versions (QVF, DeepSDF-style MLP, ours with 3D grids and 7 slots) | 3D experiments |

## Experiments (paper section → command)

| Paper | Experiment | Command (`python -m experiments.qvf_paper_benchmark.…`) |
|---|---|---|
| Table 3 (images) | 50 CIFAR-10 dogs fitted jointly, 5,000 epochs, batches of 10 | `image_study collection --model M --seed S` |
| Table 2 | images fitted one at a time (default 10; `--images 50` for the paper's count) | `image_study single …` |
| App. E | inpainting: frozen model, fresh codes fitted to half of the pixels (random half and right half), on the training images and on 32 new test images | `image_study inpaint …` |
| Sec. 5.4 | latent interpolation between fitted images (figures) | `image_study interpolate …` |
| App. C, Table 4 | Gaussian noise σ ∈ {0.01, 0.05, 0.1} on the trainable circuit angles | `image_study noise …` |
| App. D | finite-shot read-out with 100 / 1,000 / 10,000 shots per pixel | `image_study shots …` |
| extra | super-resolution: fit 50 Stanford Dogs at 64 px, render 256 px, compare with the true 256 px and with bicubic | `image_study superres …` |
| extra | out-of-distribution completion: the dog-trained model completes test images of dogs, cats, horses, deer, cars, ships | `image_study ood …` |
| Table 3 (3D) | 3 shapes, 100k signed distances each, MAE (+ Chamfer if scikit-image is installed) | `sdf_study train …` |
| App. F | shape completion from the z ≤ 0 half, with position noise α ∈ {0, …, 0.03} | `sdf_study complete …` |
| Fig. 1 | 3D latent interpolation, exported as meshes | `sdf_study interpolate …` |

Shared recipe (the paper's, as reproduced in `qvf_repro`): Adam 1e-3 for model and codes, plateau
scheduler (window 50 epochs, factor 0.9), 5,000 epochs, codes N(0, 0.01), loss = MSE + 1e-4·mean‖z‖
(3D: clamped L1 as in DeepSDF). Three seeds. Mean per-image PSNR without clipping.

## How to run (on the server, from the repository root)

```bash
# 0. checks (a few minutes, CPU is fine). Must end with ALL TESTS PASSED / SMOKE RUN COMPLETE
python experiments/qvf_paper_benchmark/verify_circuits_numpy.py
python experiments/qvf_paper_benchmark/verify_geometry_numpy.py
python -m experiments.qvf_paper_benchmark.tests
bash experiments/qvf_paper_benchmark/smoke.sh

# 1. (only for the 3D part) 3D data, once: three ShapeNet meshes (free account at shapenet.org; e.g. a chair, an airplane, a car)
CUDA_VISIBLE_DEVICES=0 python -m experiments.qvf_paper_benchmark.sdf_study prepare \
    --meshes /path/chair.obj /path/airplane.obj /path/car.obj

# 2. the runs (restartable: finished runs are skipped)
CUDA_VISIBLE_DEVICES=0 bash experiments/qvf_paper_benchmark/run_all.sh cifar 2>&1 | tee benchmark_cifar.log   # runs now
CUDA_VISIBLE_DEVICES=0 bash experiments/qvf_paper_benchmark/run_all.sh superres                               # needs Stanford Dogs arrays
CUDA_VISIBLE_DEVICES=0 bash experiments/qvf_paper_benchmark/run_all.sh 3d                                     # needs step 1

# 3. tables
python -m experiments.qvf_paper_benchmark.report      # writes experiments/qvf_paper_benchmark/REPORT.md
```

The `cifar` part needs only CIFAR-10: it is downloaded automatically to `~/.cache/cifar10` (or set
`QVF_CIFAR_ROOT`; `experiments/qvf_repro/data` is used if it already holds CIFAR-10). `superres` needs the
prepared Stanford Dogs arrays under `experiments/qvf_project_z/data/stanford_dogs_maurice/prepared_256`.
Use the GPU number the professor gives you in `CUDA_VISIBLE_DEVICES`. Runs can be split across
days: each command writes its own JSON, and existing results are skipped. Raw results, checkpoints
and figures go to `results/`, which git ignores; commit the code and `REPORT.md`.

Runtime has not been measured yet. The smoke run and the first `collection` run will show the
time per epoch; use them to plan before launching everything.

## Reading the results honestly

- **"Ours beats QVF"** only if the paired difference is positive in every seed.
- **Storage:** the spatial models keep 336 numbers per 32 px image against QVF's 64. Always put
  `qvf_code336` next to them. A win that disappears against `qvf_code336` comes from storage, not
  from the architecture.
- **Where the gain comes from:** `spatial` vs `spatial_twin` and `superposition` vs
  `superposition_dephased` say whether the quantum part itself helps. Report these even when the
  answer is no.
- **Inpainting with a hidden half:** grid codes have no global prior over a fully hidden region, so
  local models may lose there while winning everywhere else. That is a real trade-off worth stating.
- **Table 2:** `qvf_repro` could not find a setting that reproduces the paper's single-image numbers,
  so compare methods within our own runs, not against the printed numbers.

## Files

| File | Purpose |
|---|---|
| `common.py` | data, coordinates, metrics, training loop (paper recipe), MAP code fitting |
| `models.py` | 2D model registry, shared interface `model(codes, coords) -> rgb` |
| `superposition.py` | superposition field and its dephased control (repo version of the pilot model) |
| `image_study.py` | all 2D experiments |
| `geometry.py` | OBJ loading, SDF sampling (exact distance + winding-number sign), marching cubes, Chamfer |
| `sdf_study.py` | 3D models and experiments |
| `report.py` | builds `REPORT.md` with paper-format tables and paired differences |
| `tests.py`, `verify_*_numpy.py`, `smoke.sh` | checks to run before any real experiment |
| `run_all.sh` | the full queue |
