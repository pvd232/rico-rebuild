# Support-fixed training review — pass 1

Verdict: **Request changes**. One P2 blocking finding must be repaired before this workflow is pushed or dispatched. This pass reviews implementation, not model performance.

## Frozen boundary

- Base Git revision: `374b116fc59f46f03941177e6a203ce69d4a79bd`.
- Candidate: the two new files below, frozen working-tree contents atop that base; the receipt belongs in the same review-cycle commit. No future commit SHA is required to identify these exact bytes.
- `src/rico/experiments/direct_mil_support_fixed_training.py`: SHA256 `0ec34bd7dc5a6cb361bfdd1076426215c80e960d6781181e330efd87b10ed6f7`, all 336 lines inspected.
- `.github/workflows/direct-mil-support-fixed-training.yml`: SHA256 `5c71b8cd06d3ce214ecaffe5e173cbccf34473b0430777437401491dd03cf777`, all 46 lines inspected.
- Mode: independent completed review requested by the user as part of testing the parallel paths; fixed-model training takes priority under the user's later instruction.

The reviewer read the full user-provided `/Users/machina/.agents/skills/code-review/SKILL.md`. Root performed the repository inspection and isolated worktree setup through the requested git workflow. Root must preserve this rejected checkpoint and receipt as one local commit before the repair pass. Because the new workflow also has a branch/path-filtered push trigger, this rejected checkpoint must not be pushed on its own.

## Intended behavior and inspected context

Train exactly three fresh eight-epoch raw-prior MLPs using seeds 123460, 123461, and 123462. Reuse the original initializer, batch permutation, AdamW configuration, self-excluded retrieval objective, frozen teacher, coefficient memory, decoder and control-shift predictor. Change only normalized gene-family/CORUM coordinates that are zero in every FIT row. Persist that support mask and consume it without rediscovery during fresh-process verification. Replay original checkpoints and the earlier inference-only repair before training. Freeze the predeclared epoch and TUNE report before accessing HOLD truth. Publish through Viper only after fresh-process verification.

Context inspected: the original panel's `load_assets`, `prepare`, `initialize`, `representations`, `retrieval_logits`, `predict`, `collapse_statistics`, `save_checkpoint`, `train`, `verify`, and selection/output flow; base seed/optimizer constants and coefficient correlation; inference-only repair and its mask persistence; `targeted_l4_portability.restore` and `publish`; and the workflow's checkout, host assertion, training, separate verification, publication and failure-artifact steps.

## Findings

### F1 — P2, blocking: absent source hashes silently bypass original-source verification

Location: `src/rico/experiments/direct_mil_support_fixed_training.py:77`, `prepare`, specifically the conditional at line 78.

Invariant: every original source and input consumed by this causal qualification must be bound to its pinned original checksum. Missing expected identity is an error, not an exemption. The newly generated restricted metadata is an explicitly new artifact and needs separate treatment.

Observed code:

```python
for path, actual in data["hashes"].items():
    if path in expected:
        require(actual == expected[path], "Original input/source changed: " + path)
```

Failure scenario: run the unchanged panel from another checkout, with the same canonical data directories but a changed dependent module, such as `base.LR`. The hardcoded panel SHA still matches. Canonical data-path checks still pass. The dependent source has a different absolute path from the old manifest, so the conditional skips its verification. Training then uses the changed optimizer despite the policy declaring the original optimizer unchanged. Missing source entries in a manifest produce the same bypass. The downstream parity report can record drift, but it does not reject this incorrect experiment contract.

A focused local observer extracted and executed this exact loop from the candidate AST with a pinned old-checkout source key and a mutated new-checkout source key. It completed without raising: `COUNTEREXAMPLE_CONFIRMED: unpinned relocated source passes exact hash-check loop`.

Smallest repair: for this fixed-run qualification, require every `panel.prepare` hash except the explicitly new restricted metadata artifact to exist in the original expected mapping, and then compare it. If relocation is intentionally supported, resolve original hashes by explicit, unique source/input roles instead; do not infer identity by an unrestricted basename match.

Focused observer: the relocated/unpinned source example must raise; an absent same-path expected hash must raise; a matching original dependency must pass; and the one newly generated metadata artifact must remain allowed. Reread the complete repaired `prepare` slice and rerun compilation after the change.

## Other invariants checked

- The intervention cannot alter FIT feature values: the code requires exact FIT tensor equality and exact cached FIT query, identity and self-excluded coefficient equality. The prior mask's genes, FIT indices and boolean coordinates must also match.
- Scope is explicitly no-graph. Both metadata relations and loaded adjacency must be empty, so this FIT-target support rule cannot silently transfer to a graph where other nodes can affect FIT gradients.
- The original trainer file is immutable and hard-pinned. Its schedule is changed only in this wrapper process to the already selected eight-epoch checkpoint. No checkpoint weights initialize the three new fits; cached weights are used only for replay controls.
- Correction affects only the two declared sparse blocks, leaves other blocks aliased without mutation, and preserves modality-presence indicators. No AlphaGenome arrays or graph relations are selected for loading.
- Saved preprocessing, node axes, feature widths and support masks are checked during verification. Runtime manifest verification precedes loading trained checkpoints and comparing all prediction fields for all three seeds.
- Cached controls retain copied original weights. Original and repaired predictions are checked before fresh training; repaired coefficient replay must be exact, while gene-space replay allows the declared numerical tolerance.
- Training drift is recorded in parameter, loss-history and prediction comparisons rather than assumed away. `verified` means artifact/inference replay; the separately recorded `training_parity_within_1e_6` must be interpreted before making a scientific qualification claim.
- The fixed epoch and all three seeds are retained, with no seed selection. Raw HOLD truth is indexed only after `tune_freeze.json`; known earlier development-HOLD metrics are explicitly acknowledged, so this is not an independent test.
- Push execution is restricted to the named experimental branch and workflow path; checkout uses the triggering Git SHA. The job targets `rico-l4-regular-2` and asserts host `mantra-rico-l4-regular-2` before any training.
- Each Actions run/attempt has a distinct output directory. Publication follows successful training and a separate successful verification process. The existing publisher also requires the verification receipt and verifies uploaded files before writing its cloud receipt. Partial local outputs are not authoritative success.

## Mechanical evidence

- Reviewer: parsed and compiled the complete Python candidate locally and checked its frozen SHA256 and the workflow SHA256.
- Reviewer: executed the exact-source counterexample above; it confirmed F1.
- Root-reported preflight on the Mac with Torch 2.14: the candidate's `--self-test` passed, FIT outputs were bit-identical, unsupported-coordinate gradient was 0, and unseen original-minus-fixed output was 13642.503.
- Root-reported checks: Python compilation and `git diff --check` passed. The worktree contained only the two intended new candidate files before the review receipt.
- No GPU training was launched by this reviewer. Passing automation alone was not used to approve the candidate.

## Exclusions and remaining runtime obligations

This review excludes Control64 conditioning, heterogeneous graph construction, AdaPert selection/loss implementation, production promotion, and generalizing FIT-target masking to message-passing models. It does not claim the recovered inference gain will improve further with training. The necessary L4 run must establish actual retraining parity or explain any drift, report TUNE and HOLD, verify all three checkpoints in a fresh process, and persist the successful run through Viper. Runtime software versions and original input availability remain deployment context supplied by the dedicated runner.

**Final verdict: Request changes for F1.** Freeze and commit this rejected pass before editing; rerun only the focused observer and affected mechanical checks in the next review cycle.

## Pass 2 — repair review

**Current verdict: Approve** for the bounded training qualification. No open findings. This supersedes the pass 1 verdict; all scientific/runtime exclusions above remain in force.

Base: rejected review-cycle commit `3c72b85b0fcfd576979977e4dc17c86388a5e4ee`, preserved locally before repair and not independently pushed. Candidate trainer SHA256: `8a39480424cc13f3ef46fb39ab490f5c7a195e1e38e4002ec3580d0d9a98b996`. Workflow remains byte-identical at SHA256 `5c71b8cd06d3ce214ecaffe5e173cbccf34473b0430777437401491dd03cf777`.

The only implementation change replaces the two-line conditional in `prepare` with an explicit exception for this run's generated restricted metadata, followed by required membership in the original manifest and checksum equality. The comment explains the exception. No definitions or signatures changed; ordinary branches preserve the intended invariant without adding indirection. The reviewer inspected the exact patch, reread all of `prepare` in context, and verified that reversing this patch reconstructs the rejected source's exact SHA256.

The focused observer executed the repaired loop extracted from the candidate AST. Relocated unpinned source: rejected. Missing expected source entry: rejected. Matching original source: passed. New restricted metadata: passed. A changed hash at the original path was also rejected. Thus F1's counterexample is closed. Complete-file parsing/compilation and both frozen source hashes passed again. The numerical fixture and training functions themselves are unchanged.

Approval is based on the source review and closed counterexample, not automation alone. It authorizes the already requested three-seed L4 qualification; it does not assert retraining parity, a new HOLD result, or production readiness before those runtime results exist. Commit and verify this exact repaired candidate plus the appended receipt as the next review-cycle boundary before publication.
