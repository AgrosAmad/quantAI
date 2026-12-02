#!/usr/bin/env bash
# Tiny synthetic CPU run of every command (a few minutes). Results go to results/smoke and are never reported.
set -euo pipefail
PY=${PY:-python}
M="-m experiments.qvf_paper_benchmark"
$PY $M.tests
for m in qvf qvf_sin mlp qvf_code336 spatial attention5q spatial_twin spatial_no_entanglement superposition superposition_dephased; do
  $PY $M.image_study collection --model $m --seed 0 --smoke
  $PY $M.image_study inpaint --model $m --seed 0 --smoke
done
$PY $M.image_study single --model spatial --seed 0 --smoke
$PY $M.image_study ood --model attention5q --seed 0 --smoke
$PY $M.image_study interpolate --model spatial --seed 0 --smoke
for m in qvf spatial attention5q superposition superposition_dephased; do
  $PY $M.image_study noise --model $m --seed 0 --smoke --repeats 1
  $PY $M.image_study shots --model $m --seed 0 --smoke
done
$PY $M.image_study superres --model spatial --seed 0 --smoke
$PY $M.sdf_study prepare --smoke
for m in qvf_sdf mlp_sdf spatial_sdf; do
  $PY $M.sdf_study train --model $m --seed 0 --smoke
  $PY $M.sdf_study complete --model $m --seed 0 --smoke
  $PY $M.sdf_study interpolate --model $m --seed 0 --smoke
done
echo "SMOKE RUN COMPLETE"
