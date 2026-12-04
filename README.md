# quantAI

Research on quantum implicit neural representations for images, building on
QVF. Project Z develops the spatial decoder; A and B explore image encoders and
latent diffusion.

**Students setting up Z9/Z10: start with
[STUDENT_START_HERE.txt](STUDENT_START_HERE.txt) on branch `ale`.**

In your checkout, using the pinned `quantai` environment:

```bash
python scripts/student_z.py setup
```

This restores the required Z6/Z7/Z8 records and exact datasets, checks their
hashes, and prepares fresh Z9/Z10 protocols. It does not start training.
The instructions include the separate training commands and requirements for
another machine. Large old checkpoints remain on the workstation.

- [Research roadmap](instructions_for_your_great_student_.txt)
- [Student results review, 4 December 2026](student_results_review_20261204.txt)
- [Experiment documentation](experiments/README.md)
- [Saved benchmark reports](reports/qvf_benchmarks/README.md)
