# Note on the dephased-superposition inpainting results

**Scope:** the three inpainting runs of the *Superposition, dephased [control]* model only (seeds 0, 1 and 2).
Every other run in the delivery uses the original settings without change.

## What was changed
Inside each optimisation step, the code splits the visible pixels into chunks, computes the gradient on each chunk
and adds the chunk gradients together. For this model the original chunk size is 2,048 pixels. For these three runs
it was raised to 16,384 pixels. This is the same chunk size the coherent *Neighbour superposition* model already
uses in the original code.

Nothing else changed: model, data, masks, seeds, number of steps (2,000), learning rate and code penalty are all as in
the original protocol.

## Why
With the original chunk size, the inpainting runs for this model failed partway through. Diagnostic measurements showed memory growth with repeated chunks, and 2,048-pixel chunks require more of them than the coherent model. The precise cause of the failures was not established. A retry with more than twice the memory failed the same way. With 16,384-pixel chunks, all three runs completed
normally.

## Effect on the numbers
Changing the chunk size changes only the order in which the per-pixel gradients are added. It does not change the
quantity being optimised. In a short check (64 steps), fitted codes from two different chunk sizes differed by at
most 1.3e-3. The objective is unchanged, but floating-point differences can accumulate during optimisation. The full original-setting results are unavailable, so equivalence of the final scores has not been established.

Hidden-pixel PSNR (dB) of the three rerun seeds:

| Seed | training images, random half | training images, right half hidden | new test images, random half | new test images, right half hidden |
|---|---|---|---|---|
| 0 | 25.35 | 12.04 | 20.84 | 9.86 |
| 1 | 27.19 | 12.71 | 20.73 | 9.49 |
| 2 | 25.49 | 11.69 | 20.64 | 8.96 |
| mean ± std (as in REPORT.md) | 26.01 ± 1.02 | 12.14 ± 0.52 | 20.74 ± 0.10 | 9.44 ± 0.45 |

REPORT.md is generated automatically by the original report script, so it does not carry this note. Please read this
note alongside the "Superposition, dephased" row of the Inpainting table.

The records of the earlier failed attempts are kept and are available on request.
