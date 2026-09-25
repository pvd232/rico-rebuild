# Independent loss-accounting review

Verdict: **Approve the qualification-only L4 workflow.** All blocking findings in the rejected first model are closed. This approval covers CPU/CUDA fixtures, real-data numerical qualification and one disposable full-FIT update. The workflow has `GATE_ONLY: 'true'`; inspect its numerical results and measured cost before enabling a 64-update fit. No trained model or scientific result is approved by this source review.

The user's `code-review` and `code-documentation` skills and review foundations were read. The reviewer inspected every line of the new model, panel and workflow, the complete report schema, the mathematical contract, and the relevant archived encoder, objective, retrieval, input loader and checkpoint callers. Formatting-only changes were followed by inspection of the repaired slices in their final context. The rejected candidate and review remain preserved in commit `bd44686`.

## Reviewed source boundary

| File | SHA256 |
|---|---|
| `src/rico/experiments/direct_mil_loss_model.py` | `1b2ab4257b95b82452b988494ad3e81c1ec2f05c62d19cca6140da9699a8dc88` |
| `src/rico/experiments/direct_mil_loss_panel.py` | `9c12e4ab84d4988ab11cb29d7beb39eecd09148c89634452cc58c4271b457d7e` |
| `.github/workflows/direct-mil-loss-panel.yml` | `7364c60452c7287a416d990315bfaf966551c83449479f4819ab168fed9f41d6` |
| `reports/direct_mil_loss_report.schema.json` | `b66a6c8f368bdbd72f48021e30ac64ba5bea7cad40d3feae979dd780b9403186` |

The governing contract is `reports/direct_mil_loss_contract_2026-09-25.md`, reviewed revision beginning `be5b8c6`. The archived intervention model and panel are reference-only inputs and remain unchanged. The new model adopts the original parameter modules and state-dictionary names but replaces edge-wise attention storage and sparse aggregation with an equivalent dense attention operator. This is equivalence of real-number algebra, not a promise of identical float32 trajectories to the archived implementation.

## Repairs verified

**Empty-relation gradient presence.** The first candidate multiplied by a zero dense operator for absent relations, connecting zero gradients to parameters that were disconnected in the archived model. That changes AdamW decay behavior. The repaired context and propagation methods bypass globally empty relations. The fixture now checks sparse/dense forward values and every named parameter's gradient presence and value, including empty relations. Dense direct-versus-cached optimizer updates are also checked.

**Complete raw-term accounting.** `exact_train_step` now emits every computed raw term rather than filtering through the original three-name constant. The projected-gene fixture executes an actual update, requires its active correlation term in `raw_terms`, and checks that weighted terms reconstruct the differentiated scalar. Both correlation quantities remain observable in every real-data variant.

**Enforced gradient composition.** Each real `trace_gradients` call compares the independently differentiated, weighted term sum with the joint derivative for every named parameter, using `atol=2e-5`, `rtol=2e-4`. Query-role plus donor-role identity derivatives use the same componentwise criterion. Nonfinite raw terms and full-chain gradients stop execution. The deliberate dropped-donor fixture must violate that exact composition criterion; the teacher term must have no donor identity path. Reported global relative errors supplement these componentwise checks rather than silently replacing them.

**Read-only observer and inference details.** The numerical gate constructs its replica inside `torch.random.fork_rng`, so it does not reset resumed Torch RNG states. The gradient observer restores previous parameter gradients and train/eval mode and has no optimizer reference. FIT scalar evaluation now uses the same FIT-only query chunks as training, including its final short batch; adding HOLD inference does not change the earlier split's chunk shapes. The panel exposes a response subtotal that explicitly excludes teacher alignment on both splits. Type-check repairs name the imported source path, narrow nullable weighted values, and spell out the saved prediction fields without changing their semantics.

## Invariants checked

- The default scalar remains coefficient MSE plus `0.2` coefficient correlation loss plus teacher cosine alignment. Candidate A changes only the teacher multiplier to `0.2`; candidate B changes only the response-correlation coordinates to decoder-projected prediction and target, with no additive correction in that term. Coefficient correlation retains the original norm-product clamp at `1e-8`; teacher cosine retains its separate per-vector epsilon convention.
- Every FIT query uses all eligible FIT donors with its own donor diagonal excluded. The identity participates as both query and donor. Cached identity derivatives and shared-context derivatives are restored by exact recomputation before any parameter update. Shared-context gradients are traversed jointly once after chunk accumulation; direct propagation parameter routes are also retained.
- TUNE coefficient targets are checked against perturbation ordering and dimensions. TUNE queries use FIT donors. No TUNE teacher keys are fabricated; its teacher loss and full three-term total remain unavailable. TUNE response/metric gradients are diagnostic only and never passed to `optimizer.step`.
- Teacher keys, donor response values, control predictions, feature normalizers, graph topology, decoder and correction remain frozen. The graph contains fixed held-out covariates and is explicitly described as transductive. This is a full accounting of the trainable student computation, not a trace of earlier teacher or control-model training.
- Raw loss gradients are measured before clipping. Clipping, AdamW moments, decoupled weight decay and actual parameter displacement have separate records. Gradient projection shares are not interpreted as causal percentages of performance or additive AdamW update contributions.
- Per-update evaluation is post-update; the nested optimizer record describes the pre-update differentiated objective. Detailed gradient schedules, TUNE checkpoint selection and tie handling are explicit. HOLD labels are materialized only after the run's selection and successful replay; HOLD is an already observed development set.
- Checkpoints save model, optimizer, source/input hashes and RNG states before their completion record. Resume rejects changed policy, input or source identities. Fresh-process verification checks recorded file hashes and every saved prediction field before allowing verified publication. The fixed prediction tolerance is still `1e-5`, with PD tolerance `1e-6`.
- Qualification checks archived checkpoint identity and hashes, uses those weights solely as a numerical stress fixture, then reinitializes before timing one disposable optimizer step. It never reclassifies the old failed replay as verified or uses the disposable update to initialize a subsequent fit.
- New definitions have typed signatures and operation-specific docstrings. Loss-weight fields have machine-readable descriptions; the owned JSON schema documents persisted scalar, gradient, provenance, selection and qualification fields.

## Mechanical evidence

The author ran the final scoped checks in the verified Mac project environment: Pyright reported **0 errors and 0 warnings**; Ruff lint and final non-mutating formatting checks passed for both new modules. The final CPU model fixture passed: maximum direct/cached gradient errors were approximately `2.17557e-6` for early and `8.94070e-8` for late. Central finite-difference errors at an intervention parameter and a shared attention parameter were approximately `6.66851e-12` and `6.95580e-12`. The projected-response basis-sign invariance and dropped-donor/schema counterexamples passed their repaired observers. These executions were performed by the author; the independent reviewer inspected their code and received the reported outputs.

The author validated the report schema with `jsonschema` 4.26 and its Draft 2020-12 schema checker. The development dependency is recorded as `jsonschema>=4.25,<5`; no broad dependency upgrade is part of this change. Actual full-size GPU report instances are still to be produced and validated. The workflow reruns CPU and CUDA model fixtures before real-data qualification on `mantra-rico-l4-regular-2`.

## Limits and remaining execution gates

The preflight compares repeated evaluation and a newly constructed model in the **same process**. It is not described as a fresh-process checkpoint replay; the separate verification command performs that later. Actual L4 forward/backward behavior, peak memory, throughput and trained-state repeatability remain execution gates. The qualification receipt must pass at initialization, archived trained weights and after the disposable update before the experiment proceeds.

The model is nonconvex and the registered comparison is finite. The contract limits the study to three first-seed fits and, only after the declared TUNE improvement, one matched baseline/winner pair on a second seed. A negative conclusion applies to those tested loss forms and budget. No global-optimum, universal-prior-failure, or independent-test claim follows from this review. Production replacement is excluded.

One nonblocking wording issue remains in the schema's `split_metrics` description: “no observed response enters the donor bank” should specify “no observed TUNE response,” since FIT observed responses are the frozen memory. The executable paths and formal contract use the correct distinction. This wording does not block the qualification-only run.

## Addendum: numerical qualification and baseline training

Verdict: **Approve enabling the registered baseline fit for seed 123460 and 64 full-FIT updates.** The reviewed workflow change is exactly `GATE_ONLY: 'true'` to `GATE_ONLY: 'false'`, producing workflow SHA256 `d80b2b5b92b682cba32a50c8f106ded5046b1d4380708b517a22c17d8ae98d0e`; model and panel source hashes remain the approved values above. The variant remains `baseline`, teacher weight `1.0`, correlation space `coefficient`, and the decision path remains empty. This approval does not alter the registered candidate forms, selection rules, gradient schedules, tolerances or production-promotion exclusion.

The reviewer read the complete `qualification_gate.json` and `numerical_gate.json` from Actions run `36196654577`, executing commit `9cd8453ecb2c4d1223410214563c4f918eafa46d`. The qualification receipt is completed and passed. At initialization, at the archived early update-8 checkpoint, and after one disposable update, every FIT/TUNE prediction field had exactly zero repeat/new-instance error. GPU versus canonical NumPy PD discrepancies were at most `5.551115123125783e-17`. The original failed run remains unverified; its weights were used only as a numerical fixture. Source hashes in the receipt match this reviewed model and panel, and the archived model/panel hashes are unchanged.

The disposable full-FIT update took `15.7790402` seconds and peaked at `5.2900271` GiB of allocated CUDA memory. Its finite raw gradient norm was `1.988722`, below the clipping limit. Its result explicitly records that it will not initialize training. This qualifies the actual forward/backward workload without selecting or promoting that one-step state.

At the measured update cost, 64 optimizer updates alone take approximately 16.8 minutes. Four FIT gradient traces each require five complete derivative evaluations including the diagnostic metric; two TUNE traces each require four evaluations over their combined FIT-donor/TUNE-query identities. Per-update scalar inference, identity-role observations, checkpoint IO, fixtures, replay and publication add overhead. An approximately 30–40 minute baseline job is a reasonable planning estimate, not a measured completion guarantee; the existing 60-minute job timeout provides headroom. No expensive unbounded per-cell ingestion is introduced. Monitor the first detailed trace and update cadence, and use completed checkpoints if an actual execution failure interrupts the run rather than claiming success from this estimate.

The source's separate fresh-process checkpoint replay and post-selection HOLD scoring remain mandatory before verified publication. The qualification established same-process repeat/new-instance stability, not fresh-process verification of a trained candidate. No further source change is needed to begin this bounded baseline run.
