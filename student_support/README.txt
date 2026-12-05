Frozen Z6/Z7/Z8 support records

Start with ../STUDENT_START_HERE.txt and ../scripts/student_z.py.

Student branch workflow (2026-12-05): keep your current branch. The instructions
on ale show how to fetch only five support files into your existing checkout.
Use --workspace experiments/qvf_project_z/results/student_z on the student
branch so its existing ignore rules keep data and outputs out of Git.

environment.yml creates quantai-z-student on your own Linux machine. Setup
downloads datasets from public sources by default and does not look up the
author's workstation paths. No access to that workstation is required.

frozen_records.tar.gz contains 197 exact JSON files from the original completed
studies, including both prepared-data manifests. bundle.json lists every original
relative path, byte size and SHA256, the archive checksum, the original repository
root, and the source code commit at packaging time.

There are no image arrays, model weights, pickle files, or executable files in
this archive. It is sufficient for the inherited parent metrics and audit gates
of fresh Z9/Z10 runs. It is not sufficient to replay old checkpoint audits.

The installer verifies all archive members before use and preserves these bytes
under .student_z/original_records/. Path-relocated copies are separately labelled
and checksummed. New study snapshots also freeze the launcher and bundle index.

Data restoration downloads from the original public distribution endpoints;
the branch does not redistribute the image datasets. It checks each prepared
array against the original manifests, including every selected Stanford Dogs
JPEG and processed RGB checksum. Dataset limitations and split provenance in
those original manifests remain applicable.

Validate the setup adapter without a GPU:

  python scripts/test_student_z.py

Tests cover archived records, preservation of scientific protocol fields,
tampering/path traversal rejection, and correct fresh Z9-parent dispatch in
the Z10 verifier. They do not constitute new model-quality experiments.

validation_20261204.json records the clean-checkout preparation, exact restoration
of both datasets from cached source archives, local-data reuse, repeated setup,
and agreement of both reports with all 84 original per-seed measurements.

validation_remote_20261204.json records the follow-up using a newly installed
environment and actual public dataset downloads with an empty initial cache.
Its final checks and both report generators explicitly block reads of the
author's original project directory. No training is started by these checks.

validation_student_branch_20261205.json verifies fetching only the five support
files while remaining on eldana/z9-quantum-check. HEAD, tracked files and the
index stay unchanged; setup and both reports use the student checkout. Data
and outputs are ignored by that branch's existing rules.
