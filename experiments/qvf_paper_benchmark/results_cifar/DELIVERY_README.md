# QVF experiment results — 2026-12-04

## Completed new experiments
- `pilot-v2/`: all 18 runs (six models, three seeds), report, analysis, aggregate and per-image CSVs, protocol, dataset record, per-run results/starting records/completion figures, and run logs.
- `paper-benchmark/`: all 127 CIFAR tasks completed; original report, 123 result JSONs and 166 figures, finalization record, per-task receipts, validation and run logs, and a note on the three dephased inpainting reruns. Other paper studies were not run. The original scientific result files are byte-identical to the finalized archive.

## Earlier reference results
- `historical-z-benchmarks/`: existing compact benchmark exports (original QVF, Z5–Z10), reports, protocols, plots, comparisons and validation records. Z9 and Z10 are historical snapshots dated November 13, not newly completed experiments. The newly requested reruns need the original data and Z8 result paths and exact commands; no new Z9/Z10 scores are claimed.
- `historical-pilot-v1/`: earlier pilot summary, for reference only; Pilot v2 is the corrected controlled study.

## Provenance and delivery
- Shared source repository: https://github.com/AgrosAmad/quantAI ; original experiment branch `eldana/z9-quantum-check`.
- Pilot v2 source commit: `06695f5`; paper benchmark source commit: `74c53b1a341987e0b63d8ea00cb5733d72764ee3`.
- Original finalized paper archive SHA-256: `50f35340fe3059d0fae0e76c8fba25d8e1acdfad1ba8eaf2998366650ef7ccd9`.
- Delivery copies of run records and historical metadata omit machine-specific execution details and private workspace paths. Scientific measurements, parameters, seeds, source hashes and result figures are retained. Originals remain archived separately. `DELIVERY-EDITED-FILES.txt` lists the altered metadata/text copies. The inpainting note is an updated explanation of the protocol deviation.
- Datasets, model checkpoints and weights are retained separately, as requested. No trained weights are attached.
- `SHA256SUMS.txt` provides checksums of the files in this delivery (excluding the checksum file itself).
