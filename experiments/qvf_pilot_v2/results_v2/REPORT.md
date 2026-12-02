# Pilot v2 results

Protocol `qvf_pilot_v2.0`, sha256 `fd38f62c44edea8e`. Completion = frozen model, fresh codes fitted to 256 visible pixels of 32 unseen test dogs for 1,000 steps, scored on the 768 hidden pixels. PSNR is the mean of per-image PSNRs, unclipped, float64.

## Every run

| Model | Seed | Completion PSNR (dB) | Completion edge MSE | Train-probe PSNR (dB) | Train min | Flags |
|---|---|---|---|---|---|---|
| quantum | 0 | 20.4631 | 0.0060359 | 22.0220 | 10.5 |  |
| quantum | 1 | 20.6112 | 0.0057894 | 21.8631 | 10.8 |  |
| quantum | 2 | 20.7805 | 0.0058147 | 22.6734 | 10.5 |  |
| no_entanglement | 0 | 20.1679 | 0.0064310 | 20.7441 | 7.5 |  |
| no_entanglement | 1 | 20.2832 | 0.0063522 | 20.7444 | 7.0 |  |
| no_entanglement | 2 | 20.1579 | 0.0063730 | 20.9378 | 7.1 |  |
| classical_twin | 0 | 20.5354 | 0.0060431 | 21.8611 | 1.0 |  |
| classical_twin | 1 | 20.1113 | 0.0060783 | 21.7078 | 0.9 |  |
| classical_twin | 2 | 20.4103 | 0.0061284 | 21.6113 | 0.9 |  |
| superposition | 0 | 20.8170 | 0.0057104 | 22.4234 | 11.0 |  |
| superposition | 1 | 20.2552 | 0.0061828 | 21.6670 | 10.8 |  |
| superposition | 2 | 20.6115 | 0.0059616 | 22.6263 | 11.0 |  |
| superposition_no_interference | 0 | 20.8656 | 0.0056874 | 22.4710 | 9.5 |  |
| superposition_no_interference | 1 | 20.1848 | 0.0062248 | 21.6806 | 9.6 |  |
| superposition_no_interference | 2 | 20.6035 | 0.0059307 | 22.7492 | 9.1 |  |
| superposition_dephased | 0 | 20.7913 | 0.0058055 | 22.4349 | 22.2 |  |
| superposition_dephased | 1 | 20.0622 | 0.0061983 | 21.7097 | 30.0 |  |
| superposition_dephased | 2 | 20.7009 | 0.0058500 | 22.7800 | 22.1 |  |

## Contrasts (A − B, paired by seed)

| Question | A − B | Completion PSNR diff per seed (dB) | Mean | Positive in | Edge MSE diff mean |
|---|---|---|---|---|---|
| Do the entangling CRY gates help? | quantum − no_entanglement | +0.2953, +0.3280, +0.6226 | +0.4153 | 3/3 seeds | -5.05e-04 |
| Can a small classical head do the circuit's job? | quantum − classical_twin | -0.0723, +0.4999, +0.3701 | +0.2659 | 2/3 seeds | -2.03e-04 |
| Does coherent interference between neighbour branches help? | superposition − superposition_dephased | +0.0257, +0.1929, -0.0894 | +0.0431 | 2/3 seeds | +3.27e-07 |
| Does in-circuit branch mixing beat classical fusion? | superposition − superposition_no_interference | -0.0486, +0.0704, +0.0080 | +0.0099 | 2/3 seeds | +3.98e-06 |
| Does the 3x3 superposition design beat the existing spatial head? | superposition − quantum | +0.3539, -0.3560, -0.1689 | -0.0570 | 1/3 seeds | +7.16e-05 |

What is held fixed in each contrast:

- **quantum vs no_entanglement:** everything: same initial values, data, pixels and evaluation; only the CRY gates are removed
- **quantum vs classical_twin:** front end, its initial values, data, pixels and evaluation; the 7-qubit circuit (55 parameters) is replaced by an 8-wide LeakyReLU MLP (507 parameters)
- **superposition vs superposition_dephased:** identical circuit, parameters and initial values; only coherence between address values is removed before and after each mixing block (cleanest interference test)
- **superposition vs superposition_no_interference:** front end, branch circuit, data and evaluation; fusion changes from in-circuit mixing to a 14-parameter classical softmax at the end (changes the fusion mechanism too, so less clean than the dephased test)
- **superposition vs quantum:** data, codes, pixels, evaluation, and the initial values of the shared front-end layers; the architecture package differs (9 vs 5 spots, 8 vs 7 qubits, last encoder layer)

Reading rule: with three seeds, call an effect supported only if it has the same sign in every seed and is clearly larger than the seed-to-seed spread; otherwise report it as inconclusive. Lower edge MSE is better (a negative edge difference favours A).


## CAMD delivery validation

- Terminal runs: 18 completed, 0 failed.
- All 18 shards matched protocol, data, software, GPU model and original source hashes.
