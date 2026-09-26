# Selector experiment: completed code self-review

## Boundary and verdict

Base: ee9b6e5ed2e6e49d9952cbd593a45fefa80b51b9. Candidate: the task-only source snapshot bound by REVIEWED_SHA256SUMS. Scope: selector_experiment/{model,diagnostics,train,__init__}.py, test_selector_experiment.py, the new Actions workflow and PROTOCOL.md. Existing v1 model/data and the paper are unchanged reference dependencies. This is a completed self-review, not a claim of an independent reviewer or author-code certification.

Verdict: APPROVE for this bounded selector experiment, subject to the queued GPU parent-replay checks. No outstanding blocking finding. No performance improvement or faithful numerical AdaPert reproduction is established by this review.

## Scientific and execution invariants

Read-only replay changes no checkpoint. Training varies two factors while fixing parameters, inputs, loss, optimizer and stopping rules. Weighted pooling preserves forward support and total mass for given scores/noise, but intentionally changes within-support weights and derivatives. It is a diagnostic extension, not paper equation 13.

query_groups/predict access predictor inputs and aggregation counts, not expression targets. score_predictions receives the named split separately. Training, checkpoint selection, scheduling and second-seed eligibility use FIT/validation only. All-arm validation_freeze.json is written before report_test can execute. The physical cache contains all splits, which is disclosed rather than claimed to be unopened.

Initialization is identical across arms. Separate minibatch and selector RNG streams prevent removing Gumbel draws from changing dropout or row ordering. Monte Carlo uses eval mode, common noise across targets, fixed seeds and nested 16/64 draws; it averages decoded predictions. Fixed-control outputs and semantic permutation distinguish conditioning from batch effects or independent noise. Diversity alone is not evidence of accurate biological prediction.

## Resolved findings

P1: load_parent initially indexed source hashes by a relative path, but actual parent receipts use absolute Actions paths. This would fail before replay. Repaired with unique canonical-suffix resolution and missing/ambiguous-role rejection. Tests cover absolute and relative keys and duplicate roles. Parent source/raw-input/GenePT hashes are checked; the collapsed checkpoint has an additional fixed SHA256.

P2: replay/result caches could be reused after changed inputs. Added identity checks before replacing execution metadata, parent checkpoint checks before reusing replay, and freeze/checkpoint checks before reusing test results. Resume rejects changed source/config/cache bytes instead of silently restarting.

P2: decoder-of-mean-context is not mean decoded prediction. The actual diagnostic decodes inside each draw, including the fixed-control comparison. A nonlinear fixture exposes the incorrect alternative. The common-noise null fixture confirms that identical scores do not acquire artificial query diversity.

Initial mechanical failures included missing annotations, dynamic-buffer typing, an incorrectly placed complexity exception and an invalid combination of Pyright environment flags. These were repaired. Failed intermediate commands are not passing evidence.

## Recovery and queue review

last.pt is the authoritative epoch record, including current and best models, optimizer, scheduler, every RNG stream, history and stopping counters. An interruption before replacement resumes the previous complete epoch. Later history/best JSONs are derived. The small AdamW continuation test exactly matches uninterrupted parameter tensors; that is a recovery test, not full L4 numerical certification.

The new workflow shares the current fidelity job's concurrency group and lock, with cancel-in-progress=false. It leaves the existing GAT run untouched. A compute-process check fails closed if another program owns the GPU. New source paths do not match the old fidelity workflow's push filters. Both parent results must exist before replay. The 720-minute workflow limit is infrastructure protection; an interruption is resumed, not declared convergence.

## Evidence and limitations

VALIDATION.txt records the final verified local runtime and passing checks: Pyright 0 errors/0 warnings; 23 tests passed; Ruff check and nonmutating formatting passed. Twelve new selector/recovery checks run alongside eleven existing v1 checks. Runtime on the L4 reruns these focused checks and verifies both parent validation scoring conventions at tolerance 1e-6 before training. The model is then evaluated with deterministic native global-control PD as primary; batch-matched scores and Monte Carlo sensitivity remain separate.

The entire new model, diagnostic, training and workflow source was inspected, including relevant parent model/data/evaluation callers. Two bounded orchestration functions retain local C901 exceptions rather than obscuring state transitions through cosmetic indirection. No whole-dataset gradient certification, independent reviewer, recovered author recipe, convergence proof or global optimality is claimed. A validation-only signal can trigger at most one baseline/candidate pair at a second seed. Every completed arm reports native test PD after the validation freeze; none is promoted to production.
