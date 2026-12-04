# quantAI

Research on quantum implicit neural representations for images, building on
QVF. Project Z develops the spatial decoder; A and B explore image encoders and
latent diffusion.

**Students setting up Z9/Z10: start with
[STUDENT_START_HERE.txt](STUDENT_START_HERE.txt) on branch `ale`.**

On your own Linux machine, in a checkout of `ale`:

```bash
conda env create -f student_support/environment.yml
conda activate quantai-z-student
python scripts/student_z.py setup
```

This installs a new environment, reads the Z6/Z7/Z8 records bundled with the
branch, downloads and restores the exact datasets from public sources, and
prepares fresh Z9/Z10 protocols. **No access to the author's workstation is
required.** Preparation does not start training; the instructions include the
separate commands for running on your GPU. Historical trained weights are not
included and are not required by these fresh comparisons.

- [Research roadmap](instructions_for_your_great_student_.txt)
- [Student results review, 4 December 2026](student_results_review_20261204.txt)
- [Experiment documentation](experiments/README.md)
- [Saved benchmark reports](reports/qvf_benchmarks/README.md)
