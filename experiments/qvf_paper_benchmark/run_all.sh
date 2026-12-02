#!/usr/bin/env bash
# QVF paper benchmark. Run from the repository root:
#   bash experiments/qvf_paper_benchmark/run_all.sh cifar      # runs now: needs only CIFAR-10 (auto-download)
#   bash experiments/qvf_paper_benchmark/run_all.sh superres   # needs the prepared Stanford Dogs arrays
#   bash experiments/qvf_paper_benchmark/run_all.sh 3d         # needs sdf_study prepare --meshes A B C first
# Finished runs are skipped, so any part can be restarted after an interruption.
set -euo pipefail
PART=${1:-cifar}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OPENBLAS_NUM_THREADS=1
PY=${PY:-python}
M="-m experiments.qvf_paper_benchmark"
SEEDS="0 1 2"
# priority order: the paper's method and ours first, then baselines, ablations and controls
MAIN="qvf spatial attention5q superposition"
CONTROLS="mlp qvf_code336 spatial_no_entanglement spatial_twin superposition_dephased qvf_sin"

echo "== tests (must end with ALL TESTS PASSED)"
$PY $M.tests

if [ "$PART" = "cifar" ]; then
  echo "== A1. image collection, QVF paper Table 3 (needed by A3-A6)"
  for s in $SEEDS; do for m in $MAIN $CONTROLS; do $PY $M.image_study collection --model $m --seed $s; done; done
  echo "== A2. inpainting, QVF paper App. E"
  for s in $SEEDS; do for m in $MAIN $CONTROLS; do $PY $M.image_study inpaint --model $m --seed $s; done; done
  echo "== A3. out-of-distribution completion (extra)"
  for s in $SEEDS; do for m in $MAIN mlp qvf_code336 spatial_no_entanglement spatial_twin; do $PY $M.image_study ood --model $m --seed $s; done; done
  echo "== A4. gate noise (App. C) and finite shots (App. D)"
  for s in $SEEDS; do for m in qvf spatial attention5q superposition; do
    $PY $M.image_study noise --model $m --seed $s
    $PY $M.image_study shots --model $m --seed $s
  done; done
  echo "== A5. latent interpolation figures (Sec. 5.4)"
  for m in qvf spatial attention5q superposition; do $PY $M.image_study interpolate --model $m --seed 0; done
  echo "== A6. single images, QVF paper Table 2 (10 images; --images 50 for the paper's count)"
  for s in $SEEDS; do for m in qvf spatial attention5q mlp; do $PY $M.image_study single --model $m --seed $s; done; done
elif [ "$PART" = "superres" ]; then
  for s in $SEEDS; do for m in qvf spatial attention5q qvf_code336 mlp; do $PY $M.image_study superres --model $m --seed $s; done; done
elif [ "$PART" = "3d" ]; then
  for s in $SEEDS; do for m in qvf_sdf mlp_sdf spatial_sdf; do
    $PY $M.sdf_study train --model $m --seed $s
    $PY $M.sdf_study complete --model $m --seed $s
  done; done
  for m in qvf_sdf spatial_sdf; do $PY $M.sdf_study interpolate --model $m --seed 0; done
fi

echo "== report"
$PY $M.report
