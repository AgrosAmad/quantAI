# Pilot v2: analysis

All 18 runs completed (6 models x 3 seeds); none failed, none flagged as collapsed. Every run used
the committed source (SHA-256 of `protocol.py`, `models.py`, `run.py` identical across runs and equal
to commit `06695f5` on `eldana/z9-quantum-check`) and the same data (`data_record.json`).
Environment: AMD Instinct MI210, PyTorch 2.7.1+rocm6.3, Python 3.10.12, NumPy 2.2.6. This differs
from the repository environment (PyTorch 2.1.2+cu121); compare these runs only with each other.
Per-image summaries were re-derived from the per-image values and match `REPORT.md`.

## Completion PSNR on hidden pixels (dB, mean of 32 images; higher is better)

| Model | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Circuit/head params | Train time (min) |
|---|---|---|---|---|---|---|
| quantum | 20.463 | 20.611 | 20.780 | 20.618 ± 0.159 | 55 | 10.6 |
| no_entanglement | 20.168 | 20.283 | 20.158 | 20.203 ± 0.070 | 45 effective | 7.2 |
| classical_twin | 20.535 | 20.111 | 20.410 | 20.352 ± 0.218 | 507 | 0.9 |
| superposition | 20.817 | 20.255 | 20.612 | 20.561 ± 0.284 | 69 | 11.0 |
| superposition_no_interference | 20.866 | 20.185 | 20.604 | 20.551 ± 0.343 | 59 | 9.4 |
| superposition_dephased | 20.791 | 20.062 | 20.701 | 20.518 ± 0.397 | 69 | 24.8 |

## Contrasts (A − B, paired by seed)

| Question | A − B | Per seed | Mean | Same sign | Edge MSE favours A | Train-probe PSNR favours A | Verdict |
|---|---|---|---|---|---|---|---|
| Do the entangling CRY gates help? | quantum − no_entanglement | +0.295, +0.328, +0.623 | **+0.415** | 3/3 | 3/3 | 3/3 | **Supported** (consistent; replicates pilot v1) |
| Can a small classical head do the circuit's job? | quantum − classical_twin | −0.072, +0.500, +0.370 | +0.266 | 2/3 | 3/3 | 3/3 | Inconclusive on completion PSNR; edge and training fit favour the circuit in every seed |
| Does coherent interference between neighbour branches help? | superposition − dephased | +0.026, +0.193, −0.089 | +0.043 | 2/3 | 2/3 | 0/3 | **No detectable effect** |
| Does in-circuit mixing beat classical fusion? | superposition − no_interference | −0.049, +0.070, +0.008 | +0.010 | 2/3 | 1/3 | 0/3 | No detectable effect |
| Does the 3x3 design beat the spatial head? | superposition − quantum | +0.354, −0.356, −0.169 | −0.057 | 1/3 | 1/3 | 1/3 | No improvement |

With n = 3 the t-based 95% intervals are wide (entanglement: −0.03 to +0.86 dB); the verdicts rely on
sign consistency across seeds and across metrics, as stated in the protocol, not on significance.

## Statistics (full tables in `STATS.md` and the `stats_*.csv` files)

Seed level (n = 3 paired seeds; primary):

| Contrast (completion PSNR) | Mean | 95% CI | p (t, df=2) | Holm p | Seeds favouring A |
|---|---|---|---|---|---|
| quantum − no_entanglement | +0.415 dB | [−0.03, +0.86] | 0.057 | 0.29 | 3/3 |
| quantum − classical_twin | +0.266 dB | [−0.48, +1.01] | 0.26 | 1.00 | 2/3 |
| superposition − dephased | +0.043 dB | [−0.31, +0.40] | 0.65 | 1.00 | 2/3 |
| superposition − no_interference | +0.010 dB | [−0.14, +0.16] | 0.80 | 1.00 | 2/3 |
| superposition − quantum | −0.057 dB | [−0.97, +0.86] | 0.81 | 1.00 | 1/3 |

For the entanglement ablation the related metrics agree and are individually clearer at seed level:
completion edge MSE p = 0.012, completion MSE p = 0.027, training-image PSNR p = 0.018 and training edge MSE
p = 0.009 (all 3/3 seeds). With three seeds no test can be strong (an exact sign test cannot go below p = 0.25),
so the verdicts rest on the pre-specified consistency rule.

Image level (same 32 test images in every seed, difference averaged over seeds; secondary): the quantum head beats
no_entanglement by +0.42 dB [bootstrap 95% CI +0.21, +0.63], Holm p = 0.003, and the classical twin by +0.27 dB
[+0.13, +0.40], Holm p = 0.003. All superposition contrasts have intervals spanning zero. Image-level tests show
that an effect is spread across images; they do not replace training replicates. For the classical-twin contrast,
the image-level result is clear but the seed-level result is not (one seed reverses), so it stays inconclusive
until more seeds are run.

## What we learn

1. **Entanglement inside the 7-qubit spatial head matters.** Removing the CRY gates lowers completion
   PSNR (+0.42 dB for the full circuit), edge error and training fit in every seed. The same direction held
   in pilot v1 (all three seeds), so the finding survives the sampling correction. It shows the gates matter
   within this architecture, not that no classical module could match it.
2. **The circuit holds its own against a 9x larger classical head** (55 vs 507 parameters): better edge
   error and training fit in all seeds, better completion PSNR in two of three. Not yet a robust win; the
   classical head is also about 12x faster to train in simulation.
3. **The neighbour-superposition design gives no measurable benefit.** With matched sampling, the coherent
   model, its dephased control and its unmixed control are indistinguishable (mean differences 0.01–0.04 dB,
   inconsistent signs), and none beats the existing spatial head. The apparent gain in pilot v1
   (+0.39, +0.21, −0.08 dB over the unmixed control) did not replicate (now −0.05, +0.07, +0.01 dB), so it was
   most likely seed noise and/or the v1 sampling mismatch. Interference between neighbour branches, as
   implemented here, does not improve completion.
4. The dephased model was the slowest (≈25 min per run) and offered nothing over the coherent one.

## Limits

Small pilot (1,024 training images at 32x32, 10,000 steps, 32 test images, 3 seeds), exact simulation
only, one classical-head width, one evaluation mask. A different GPU/software stack than the main Z
studies. These results answer the pilot's mechanism questions; they are not a Z-protocol benchmark.

## Suggested next steps

- Treat the superposition idea as a documented negative result; do not port it into the Z protocol as is.
- If the entanglement and classical-head questions matter for the paper, re-test them on the selected Z
  architecture under the full Z protocol (and, for the classical head, a small width sweep).
