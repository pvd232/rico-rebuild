# Where should the shared encoder learn response neighborhoods?

**[Completed continuous pilot](CONTINUOUS.md)** · C passed the gate and scored 0.668977 on adjusted TUNE, compared with 0.668988 for U. HOLD outcomes remain sealed.

**[Lean proof and VIPER gradient replay](optimal_mass/README.md)** · The budget requires attenuating four of 168 epoch-5 blocks. The [original pilot](PILOT.md) used the global veto.

This experiment keeps the existing two-layer heterogeneous graph, disables static interaction messages and retains the direct STRING112 coordinates. It asks whether supervision on the student query improves prediction compared with supervision on the projection that feeds the graph. The [protocol](protocol.md) fixes the hypotheses, exclusions, training schedule and decision rules.

## What the replay established

The reference run for seed 123464 matched the archived run for all 16 student epochs, all 41 teacher epochs, all recorded losses and all 16 batch and mask digests. At the fixed epoch-16 checkpoint the maximum difference was zero for both raw and adjusted TUNE predictions. All 196 model state entries matched, including shape, dtype and tensor bytes. The teacher and training snapshot files also matched their archived SHA-256 digests.

[Replay comparison](evidence/comparison.json) · [Original worker audit](evidence/regenerated.json) · [Replay audit](evidence/audit.json)

The original training worker used a response archive beginning with SHA-256 `09517cfa`. The Mac copy used to specify v2 begins with `7dab1ba9`. Regeneration exactly reproduced the original worker artifact. Of 4,105 ZIP entries, only the PyTorch serialization identifier differed. Restoring the Mac serialization metadata reproduced its full SHA-256 and manifest. The only changed checkpoint field was `input_manifest_sha256`. Keep both identities when tracing the run.

### Test of hidden response access

At the trained reference weights we recreated the FIT mask for the third batch of epoch 4. We replaced all 341 hidden responses with distinct large values in the seed table, dynamic proxy lookup, and both together. Each test ran on the full bank of 1,703 queries at graph chunk sizes 64 and 37. All six tests reproduced the queries, anchor logits and parameter gradients exactly. The visible control changed a query coordinate by up to 1.117756. The graph injection and both graph layers had nonzero gradients. The test concerns forward access at fixed parameters and targets. It cannot establish generalization to independent perturbations.

[Six masking checks and gradient norms](evidence/sentinel.json) · [Feature correction and HGNC order](evidence/correction.json)

## Paired experiment

| Arm | Training change |
|---|---|
| U | Zero the 112 scaled coordinates only for the 168 FIT, 2 TUNE and 5 HOLD rows with empty STRING profiles. Keep all base losses. |
| A | Start from U, verify identical step-zero predictions and optimize W alone for 180 full-bank steps. |
| B | Add neighborhood cross-entropy to the clean 256-dimensional projection on steps 45–224. |
| C | Apply it to the clean 128-dimensional query after graph injection. Recompute all candidates under the same 341-donor mask. |
| D | Apply both, splitting one gradient budget equally. |

For B–D each loss uses the current minibatch against every nonself FIT candidate. Rows excluded as donors can still be candidates. [The objective](placement/neighbors.py) retains gradients through both sides of the similarity and the FIT normalization. [The training hooks](placement/hooks.py) cap auxiliary gradients by block, record conflicts, and measure actual parameter changes. The post path checkpoints the graph calculation to limit memory. The original reconstruction path keeps its separate root-only mask.

[The adapter](placement/integrate.py) checks the generated training and graph source digests before making isolated edits. Each fit has independent model, optimizer and teacher state. [The monitor](placement/monitor.py) compares draws, keys, initial weights, noise, masks, first-step gradients and updated parameters against U. It checks for collapse, excessive clipping and frequent vetoes. An alarm blocks expansion. A partially trained worker starts over from the seed.

## Reproduction

Use the original FIT-only material and runtime hashes in [setup.sh](setup.sh). Run on a private, identity-verified Spot L4 with the attached worker account. Supply the expected VM name, numeric instance ID and zone as VM, INSTANCE and ZONE. Recover the source receipt below, place the files under its cloud directory in the worker root, and keep the placement package and shell scripts alongside them. The source receipt includes the frozen input builder, availability mask, archived TUNE predictions and serialization metadata. No HOLD truth belongs on the worker.

Run these commands from the worker root. Execute only the fits that pass the preceding gates. The paired runner checks epoch 5 while the pilot continues. Read its exit status before launching further arms. A restart from an intermediate checkpoint has yet to be validated.

```bash
bash reference.sh
bash gate.sh
env/bin/python -m placement.checks
bash fit.sh U 123464
env/bin/python -m placement.monitor U 123464 16
bash paired.sh C 123464
bash paired.sh B 123464
bash paired.sh D 123464
```

Repeat the four fits for seeds 123465 and 123466 only after pilot acceptance. Keep per-fit bundles and SHA-256 receipts. The scoring host must have the matching per-arm directories and the archive root containing the original STRING112 and sequential replay evidence. Run `python -m placement.decision lock "$ARCHIVE"` there, preserve the lock and its digest, then run `python -m placement.decision hold "$ARCHIVE"` once. The HOLD command recomputes the TUNE lock and requires exact equality before opening labels. Score differences are paired by gene and seed, with 20,000 paired bootstrap resamples using seed 1221.

## Evidence

The [source receipt](evidence/placement_source_1221.receipt) pins the experimental adapter, staged inputs and replay materials. The [gate receipt](evidence/placement_gate_1221.receipt) pins the parity and leakage checks. Both refer to the existing VIPER workspace `bami_milfactor_1221_1633`. The [checkpoint object](evidence/reference-object.json) records the generation of the replay bundle. The source archive predates the standalone scoring utility. The branch records the latter separately.

## Validation

The numerical fixture passed on the Mac and the L4. The repository scans each exited 1. The pre-change and post-change diagnostic lists are identical. Ruff reported 1 active and 629 archived findings. Pyrefly reported 125 active and 621 archived findings. The new package passed both targeted checks.
