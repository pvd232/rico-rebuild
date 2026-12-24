> Historical record. The [conflict diagnostics amendment](README.md) supersedes the veto and alarm rules for the new C and D runs.

# RICO | Where should the shared encoder learn response neighborhoods?

**Training protocol v2 · 21 December 2026 · Proposed experiment**

Test whether supervising the student’s graph-conditioned query improves prediction over supervising its annotation projection. Use the existing heterogeneous graph and the reconstructed non-Family64 training recipe. Keep the graph topology and inputs fixed during the first test. Introduce native STRING edges only after deciding where to apply supervision.

**Primary comparison.** Compare C against B on adjusted TUNE Pearson Δ at the same epoch and across the same three seeds. Compare C against U to establish that C improves the matched baseline. Compare against A to decide whether it is worth replacing the sequential update. Those are three different questions.

**What changed from v1.** The first experiment now isolates loss placement. The prior proposal mixed changes to the loss, graph and missing-profile treatment. The first review also identified a broken gradient path under whole-node masking. Sections 5–7 address those findings. This is a new specification. The earlier protocol and review remain unchanged.

## 1. Evidence and limits

One score is the mean per-perturbation Pearson correlation of predicted and observed changes across 5,000 genes. Average the three fitted scores equally. All rows below use 82 TUNE and 272 HOLD perturbations, with the rebuilt 10,462-control reference. The graph switch in the first four rows controls static interaction messages. Both settings retain direct STRING112 features and the other heterogeneous relations.

| Archived configuration | TUNE | HOLD | Selected eight on HOLD | Other 264 |
|---|---:|---:|---:|---:|
| Direct STRING112, static messages off (R) | 0.669944 | 0.629259 | 0.534842 | 0.632120 |
| R after 180 projection updates (R+180) | 0.667838 | 0.632102 | 0.552173 | 0.634524 |
| Direct STRING112, messages on | 0.669754 | 0.629067 | 0.559529 | 0.631175 |
| Messages on after 180 updates | 0.668376 | 0.631719 | 0.570532 | 0.633573 |
| Earlier joint imputer, observed where available | 0.664601 | 0.626774 | — | — |
| Ridge Family64 + STRING112 | 0.672773 | 0.633814 | — | — |

**Evidence review.** Five independent reviewers checked objective semantics, data flow, optimizer and memory behavior, experimental design, and scores. The score audit matched 12 starting checkpoint identities and 24 baseline prediction arrays. Only the 6,766 × 256 projection changed during the replay. Six rebuilt and six historical runs each gained on HOLD and lost on TUNE. They reuse three seeds across related settings. They are not twelve independent replications. The replay reproduces the measured behavior, while the original historical run ID remains unconfirmed.

| Rebuilt replay | Mean HOLD change | Descriptive 95% paired interval | Mean TUNE change | Descriptive 95% paired interval |
|---|---:|---:|---:|---:|
| Static messages off | +0.002843 | +0.000308 to +0.005772 | −0.002106 | −0.004840 to +0.000378 |
| Static messages on | +0.002652 | +0.000012 to +0.005882 | −0.001379 | −0.003585 to +0.000879 |

**Why the eight tell a different story.** All eight have at least one FIT STRING partner. SRBD1 has 1, CDC123 3, ELP5 and MTPAP 4 each, RNMT 7, GFER 8, SAP18 14 and ZCRB1 17. With interaction messages on, their mean rose by 0.011004 and the other 264 gained 0.002399. Both groups improved in all three seeds. Subtracting rounded endpoints can differ in the final decimal.

We cross-referenced the replay rows with the graph audit. On the five naturally missing HOLD profiles the mean change was **−0.004145 with static messages on and −0.000689 off**. On the two naturally missing TUNE profiles it was −0.018431 and −0.035866. These are tiny, post hoc groups. The earlier GNN’s 0.632921 was measured on 267 deliberately hidden profiles. Its observed-plus-imputed score across all 272 was 0.626774. The new experiment targets overall response prediction. It cannot establish a solution for naturally missing profiles.

**Keep comparisons honest.** The 0.633621 score used historical training, masking weight 3.0 and rebuilt scoring. Rebuilt R uses 0.10. Exclude that historical rescore from the rebuilt training ranking. The Family64 reference selected epochs 6, 8 and 7 on TUNE, unlike the fixed-epoch students. The prior dual STRING/physical TUNE value is corrected to 0.672871 from its saved summary, with HOLD 0.629877. No earlier score is a new v2 result.

## 2. Paired arms and training cost

Use seeds 123464, 123465 and 123466. Synchronize initial common tensors, permutations, cell draws, teacher trajectory, query noise and donor masks across U–D within each seed. Archive their digests separately. Reuse teacher states only after matching every refresh. C in v2 always means post-graph supervision. The v1 coverage correction is now U.

| ID | Definition | What changes |
|---|---|---|
| R / R+180 | Archived direct reference and its sequential replay | Uncorrected baseline for numerical parity and performance |
| U | Matched untreated student | After projection and scaling, zero the 112 coordinates for unavailable STRING profiles in teacher, student and retrieval. No new loss. |
| A | U followed by the 180-update replay | Update the annotation matrix only, with the corrected input artifact pinned |
| B | U with neighborhood loss on the 256-dimensional annotation representation | Joint pre-graph supervision |
| C | U with neighborhood loss on the 128-dimensional graph-conditioned student query | Joint post-graph supervision |
| D | U with both losses in the same steps | Split a single gradient budget equally across B and C |

This requires **12 fresh main student fits plus three short continuations**. A begins from the saved U checkpoint for each seed. R parity runs, conditional controls and subsequent phases are separate costs. Use seed 123464 for the full parity check. Check all three archived R records. Rerun all three references if the execution stack changes materially. Retain a pilot seed in the three-seed comparison only if it used the final protocol unchanged.

The first phase keeps the direct STRING112 input and disables static interaction relation 0. The regulatory, region, DepMap and dynamic donor paths stay enabled. The original graph includes evaluation genes as prior-only neighbors. One reviewer counted 9,457 gene edges from evaluation nodes into 1,531 FIT roots on the archived input. This is transductive use of priors. No evaluation outcomes may enter training. Strict inductive evaluation would require rebuilding every matched arm.

## 3. Mathematical definition

Let F index 1,703 FIT perturbations in the saved order. Let Y be the rebuilt FIT response matrix of shape 1,703 × 5,000 from the trainer’s `fit_truth`. Use its cosine geometry, without subtracting the row mean. Pearson is the evaluation metric. Let X be the archived FIT-scaled annotation matrix and W the shared trainable 6,766 × 256 projection.

### Fixed target

For each i in F, compute cosine similarity to the other 1,702 responses. Exclude self before selecting the largest 96 values. Keep the original top-k implementation and input order, freeze both the indices and probabilities, and record any ties at the boundary. Stop gradients through all targets.

```text
J_i     = top96 over j ≠ i of cosine(Y_i, Y_j)
P_ij    = softmax over J_i of (cosine(Y_i, Y_j) / 0.20)
P_ij    = 0 outside J_i
```

The division by temperature is inside each softmax. Compute the target once from FIT. Use the same frozen tensor in every arm. The main student never consumes this tensor as an input.

### Student representations

For a clean student pass, let Z_pre = XW before identity noise. Let a = FIT_standardize(XW) be the column-standardized annotation coordinates before row normalization and s the corrected observed STRING112 coordinates. Let m be the 64-dimensional output of the two-layer heterogeneous graph under the mask in section 4. Z_post is the normalized 128-dimensional output of the student query network after adding the existing graph injection to the first identity projection. Use the resulting query before retrieval.

```text
h       = Linear368→256([a, s]) + Linear64→256(m)
Z_post  = row_L2(query_projection(remaining_student_body(h)))
V(Z)    = row_L2((Z − mean_F(Z)) / max(population_sd_F(Z), 1e−6))
S_ij    = dot(V_i, V_j) / 0.10
logQ_ij = S_ij − logsumexp over k ≠ i of S_ik
CE(Z)   = −mean over i in batch of sum over j in J_i of P_ij × logQ_ij
```

Use the same differentiable FIT-column normalization and row L2 normalization in B, C and D. Apply the post transform even though the student query is already row-normalized. For pre, use the unstandardized projection output as the input to V. Exclude self from the denominator. Gather the 96 positive log-probabilities so zero target mass never multiplies negative infinity. Keep gradients through both sides of every score, including normalization across the full bank.

This loss compares **student to student**. Actual retrieval compares the student to teacher keys through a learned 496-dimensional metric. The proposed loss does not force inference donor probabilities to equal P. A student-to-teacher loss would answer a different question.

## 4. Prevent the candidate bank from exposing the query response

**The failure case.** Suppose i is in the minibatch. The old leave-one-out reconstruction hides response i from its own graph. Candidate j can still receive i’s response through a neighbor or donor proxy. Then the similarity between i and j can reflect the response it is meant to predict. Detaching j would keep that information in the forward pass. The archive review counted 43,548 distinct nonself FIT-to-FIT pairs through gene relations 1–7 even with static interaction messages disabled. This establishes a possible route, not evidence of HOLD leakage.

Use the following algorithm for every active joint step.

1. Draw the original student minibatch I and hidden donor set H. H contains every row in I and has 341 rows. Preserve the ordinary noisy response pass and the existing full-FIT reconstruction pass, each with its own original rules.
2. For C and D, compute a **separate clean query bank** for all 1,703 FIT roots with the same H. For root r exclude H and r from observed response seeds and all proxy donors, through both hops. Use the root’s own graph descriptor. Never reuse the unmasked full-FIT queries, stale fixed packs, teacher keys or response predictions as neighborhood candidates.
3. Recompute eligible similarities from the current W. Apply H before finding the top 17 candidates, drop the root and keep 16 at temperature 0.18. Verify both the packed seeds and the direct lookup of `ep.values` in the proxy reweighting code. Cache only mask-independent structure, or bind cached outputs to the exact mask, root, weights and graph revision.
4. Use all 1,702 nonself candidates for each anchor in I. A hidden gene can be a similarity candidate with its outcome withheld. It cannot be a response donor. In B, compute the same anchor rows and denominator from annotations. No extra identity noise, new cell draw or teacher refresh during the auxiliary pass.
5. Each loss averages only the current I rows. Backpropagate once through the weighted total. Any query-bank recomputation must use the same pre-update parameters and mask.

This is FIT-conditioned supervision. Visible FIT responses and FIT-trained states remain available under the original rules. The invariant concerns forward access to hidden values with parameters, targets and fitted preprocessing held fixed. A priors-only claim would require a separate control.

### Exposure and memory

There are 13 batches of 128 and a final batch of 39 per epoch. Use 16 epochs and the original 32-epoch learning-rate horizon. Steps 1–44 use only the base objective. Steps 45–224 offer 180 joint contributions, covering **21,883 anchor presentations** before any veto. A uses 180 full-bank steps, or **306,540 anchor presentations**. C and D each compute 306,540 extra root embeddings before any recomputation. The number of anchor losses is much smaller. A versus C therefore compares complete training recipes. It does not isolate timing.

Compute logits of at most 128 × 1,703 per step. If the full gradient graph is too large, evaluate clean chunks with frozen numerical state, concatenate them, differentiate the global loss with respect to the complete embedding tensor, then recompute each chunk with autograd and its matching slice of that derivative. Accumulate parameter gradients before any optimizer update. Check the resulting vector–Jacobian products against the monolithic path. Per-chunk normalization or detached candidate keys change the objective.

## 5. Preserve the successful training recipe

| Component | Fixed setting |
|---|---|
| Input and initialization | 6,766 annotations, FIT scaling and FIT-only SVD256. Zero and freeze 403 unsupported rows. Use the archived sign rule, scaling and row order. No Family64 initialization. |
| Identity and graph | 256 + 112 = 368 input coordinates. Two 64-dimensional graph layers, two heads of 32. Preserve original zero 64 → 256 graph injection at initialization. |
| Query and retrieval | 368 → 256 → 256 → 128. Concatenate 128 + 368 for retrieval. Identity-initialized 496 × 496 metric, initial temperature 0.115 and initial log scale ratio 0. |
| Response | Fixed 128-dimensional response basis, rank-32 pooled process readout, depth zero, original 128 × 5,000 reconstruction head. Residual reliability 0.75 at scoring. |
| Teacher | Train for 25 epochs then one refresh after each student epoch. 41 total. FIT keys and teacher weights are outside the neighborhood loss. |
| Student | 224 steps. Preserve original hidden masks, 0.6 annotation noise factor in the ordinary response path, gain accumulation and constraints. Stop after epoch 16 without early stopping or best-epoch substitution. |

Use AdamW with betas (0.9, 0.999) and epsilon 1e−8 except for the original separate decoder gain optimizer. Preserve the archived teacher rate of 0.001 and decay 0.0001. For student epoch e, multiply all rates below by 1 through epoch 8, then by 0.1 + 0.45 × [1 + cos(π × (e − 8)/24)]. The final factor is 0.775.

| Student group | Initial rate | Weight decay |
|---|---:|---:|
| Student body and existing graph | 0.001 | 0.0001 |
| Annotation projection, existing reconstruction head, process and context groups | 0.001 | 0 |
| Retrieval metric | 0.0003 | 0 |
| Log retrieval temperature | 0.0001 | 0 |
| Log annotation/interaction ratio | 0.03 | 0 |
| Decoder activity gain, separate Adam once per epoch | 0.05 | 0 |

**A and the archived sequential check.** Copy U’s epoch-16 checkpoint. Pin the corrected interaction data, split order, graph state and response bank. Verify the zero-step adjusted predictions against U. Use a fresh AdamW optimizer on W alone, rate 0.0008, decay 0.0001, 180 full-batch steps and the pre objective. Recompute dynamic similarities for inference. Compare all state tensors to the starting checkpoint. Only W may change. Log steps 0, 10, 45, 90, 128 and 180. The original historical recipe did not document decay. This is the verified replay convention.

### One gradient budget for simultaneous objectives

Use the generated direct trainer’s base loss exactly once, including the 0.10 full-query reconstruction term and 0.10 masked donor loss. Preserve the other weighted terms. For the response reference gradient r, sum the existing weighted gene-correlation and coefficient terms without applying their weights again.

| Arm | Pre share | Post share |
|---|---:|---:|
| U | 0 | 0 |
| B | 1 | 0 |
| C | 0 | 1 |
| D | 0.5 | 0.5 |

For each enabled loss k, measure its unweighted gradient g and the reference gradient r separately on W, the student body, final query projection, graph injection, graph layers one and two separately, and the active regulatory evidence and context encoders. Keep blocks disjoint. Use structural reachability from the forward graph. Distinguish an absent gradient from a computed zero.

```text
ramp(t) = clamp((t − 44)/14, 0, 1)
limit_k = min over reached blocks with nonzero g of
          0.25 × share_k × norm(r) / (norm(g) + 1e−12)
c_k     = ramp(t) × min(share_k, limit_k)
total   = base + stop_gradient(c_pre) × CE_pre + stop_gradient(c_post) × CE_post
```

If a reached block has nonzero g and zero r, suppress that auxiliary. If both norms exceed 1e−12 and the cosine is below −0.5 in any reached block, veto that auxiliary for that step. Ignore zero g in the minimum. If all expected gradients are missing or zero, skip, record the reason and investigate. Never transfer a vetoed share to the other loss. Omit skipped terms from backward and keep any unused private gradients unset. Do not clear shared gradients from the base loss.

This caps the sum of the two weighted auxiliary gradient norms at 25% of the reference norm per monitored block before clipping. The 25% limit, 14-step ramp and −0.5 veto are proposed safeguards. They give no bound on AdamW updates. Clip the combined student gradient norm at 5, step once, apply the original constraints and log actual deltas. Audit optimizer coverage after all parameters are attached.

## 6. Acceptance checks and decision

**Before scaling.** Run R through epoch 16 with seed 123464. Verify all 16 stream digests, teacher trajectory where available, 224 student steps, 41 teacher epochs, terminal multiplier 0.775 and original TUNE outputs. The standard repository code selects peak TUNE while the executed trainer forced epoch 16. Archived peak epochs were 13, 13 and 15. Compare unadjusted predictions to `tune_predictions.npz` and adjusted predictions to `predictions.npz` separately. Require exact replay on identical deterministic hardware. For ports use per-element absolute and relative tolerances 1e−5 and mean Pearson tolerance 1e−6. Never use generic configuration labels to infer Family64 participation.

| Test | Required result |
|---|---|
| Zero-weight control | B, C and D with auxiliaries disabled reproduce U’s forward predictions, base gradients and one optimizer update. Preserve the original RNG sequence. |
| Hidden-response sentinel | Hold labels, preprocessing, parameters and masks fixed. Change each hidden response at the seed source and proxy table. Every candidate representation, anchor logit and auxiliary gradient remains unchanged. Test one-hop and two-hop routes, cold and warm caches, and different chunk sizes. Perturbing an eligible contributor must change a connected fixture. |
| Full reconstruction | Preserve the archived root-only exclusion on its own pass. Never route those keys into neighborhood CE. |
| Gradient reach | Verify the 256-dimensional pre loss reaches W. Trace post loss into the final projection, student body, injection, both layers, eligible relation parameters and W. Check a supported path after zero-initialized injection has moved. Distinguish actual graph influence from dense query features. |
| Gradient accounting | Match dense and gathered CE and derivatives, including candidate contributions. Verify a conflict isolated to the query projection triggers the veto. Check D’s total budget, the vetoed term’s unused share and zero private optimizer-state movement. |
| Restart | Use an uninterrupted pilot unless a dedicated restore path passes. Test interruptions after epochs 2 and 4. Restore student, teacher and keys, all optimizer and cell-pool states, auxiliary counters, history and RNG. Match next-step and final predictions. |
| Compute | Profile step 45 with every probe and backward pass. Report time, peak memory and root count. Verify chunked and monolithic losses and gradients on a tractable fixture. Validate a complete pilot through epoch 5 before expanding. |

Stop immediately on an invalid donor, hidden-label dependency, future-split outcome access, nonfinite value, changed frozen row, missing trainable tensor or parity failure. Pause for diagnosis if an auxiliary is suppressed on over half its eligible steps in epoch 5, mean off-diagonal cosine exceeds 0.98 for two epochs, or clipping exceeds half the steps for two consecutive epochs when U does not. Treat these as engineering alarms. A change to the protocol requires rerunning affected paired comparisons. A small TUNE difference on the pilot seed is not a stopping rule.

**VIPER evidence.** Record source and data hashes, HGNC order, corrected feature digest, target IDs and probabilities, all initial weights, run IDs, per-seed manifests, mask and RNG digests, optimizer ownership and checkpoints. Save the following measurements with each run.

- Every step: unweighted losses, weighted contributions, both branch coefficients before and after veto, counts of active rows, learning rates, gradient norms and pairwise cosines by block, pre-clip norm, clip factor, actual parameter changes, and reasons for all skips.
- First and last batch of each epoch: per-relation message RMS, gate mass, attention entropy, graph injection norm, proxy and retrieval donor eligibility, active edges, time and memory.
- Every epoch: TUNE before and after adjustment, effective donors (reciprocal sum of squared weights), off-diagonal cosine, effective rank, top-16 overlap with target top-96, and per-query predictions. Keep unmasked and masked diagnostics distinct.
- Epochs 4, 8 and 16: recompute the same 128-dimensional query with graph injection zeroed and otherwise identical inputs. Compare auxiliary CE and TUNE response predictions. This measures reliance at inference.

### Decision rule fixed before training

Use adjusted TUNE at epoch 16 for U, B, C and D. Score A after update 180. Use the three seed means with each seed weighted equally. Use unrounded means. A win requires a strictly higher mean and at least two of three positive paired seed differences.

1. Keep the stronger TUNE incumbent of R and R+180, breaking exact ties toward R. The current incumbent is R. Allow U to replace it only with a win.
2. A, B, C and D each have to beat U and the original incumbent to qualify. Pick the highest mean among eligible arms, breaking exact ties in order A, B, C, D. With none eligible, retain the better qualified baseline from step 1.
3. Report C−B for location, C−U for added value, C−A for practical comparison, and D−B and D−C for complementarity. Call C the preferred placement only if it wins against B as well as U. A win for D does not establish complementarity unless it beats both single placements. A failed joint comparison is a valid result.
4. Lock choice, configurations, prediction digests and expected comparisons before evaluating HOLD labels on the scoring host. Report all 272 queries first and the selected eight, other 264, 267 covered and five missing separately. Publish all three scores and means, seed-averaged paired differences per gene, medians, win counts and 20,000 paired query bootstrap draws with seed 1221. Show the five largest gains and losses and the sensitivity to excluding the five largest gains. Intervals are descriptive, conditional on the trained models.
5. Compare the locked challenger to R+180 (0.632102) and separately to Family64 (0.633814). A higher observed score does not establish a fresh state of the art. Never switch the TUNE winner based on HOLD. Both splits have informed prior design. Reserve an independent evaluation for any generalization claim.

**When an attribution control is needed.** C also changes width, nonlinearity and access to direct STRING features compared with B. If attributing a gain to direct training of graph relations, run C-stop across three seeds. On the auxiliary path only, detach the 64-dimensional graph output immediately before the 64 → 256 injection. Preserve the forward values and all base response gradients. Verify per-step forward equality at matched weights and zero auxiliary gradient into graph operators. Use C’s corresponding recorded coefficient sequence for this paired control so removing gradient blocks cannot relax the cap. Report any budget overrun separately and treat the contrast as diagnostic. For D use the identical intervention on its post component.

## 7. What survives from the graph proposal

**Stage two, conditional on a viable placement.** Lock the selected recipe first. Compare static interaction messages off, corrected cosine top-four messages, and native weighted STRING messages. Use the same corrected direct input, allowed FIT sources, FIT-to-evaluation direction, two layers, scheduling and gate in the two enabled arms. Leave other relations unchanged. Reuse the off result only with identical inputs and routing. Two new three-seed arms cost six additional fits. If the baseline wins, stop phase one without silently moving to a new model.

- Reuse slot 0. Use identity source, target and value maps with the original attention initialization. Keep native presence separate from all legacy blend and context checks. Apply the new per-layer residual gate after the affine gene context in both packed and diagnostic paths. Initialize sigmoid gate 0.05. Force exact zero for the parity test. Check isolated, interaction-only and mixed nodes after graph injection is nonzero.
- Exclude empty source profiles from top-four selection. Use the same availability rule for both enabled arms. Normalize positive native weights per destination without self loops. Check the 49,260 directed FIT entries before any edge masks. Profile the two-hop expansion, since the current compiler can generate at least 3,661,538 first-layer STRING edge occurrences for a full FIT pass.
- Keep the v1 link head disabled. For a later explicit reconstruction study, withhold pairs in both directions before either hop, retain visible positive partners where possible, remove observed positives from the candidate set and strip direct STRING inputs on that auxiliary pass. Check gradients by layer and verify invariance to edits of withheld edges. Whole-profile masking remains a diagnostic for missing genes. It cuts the final layer’s STRING gradient in the proposed root-only decoder.
- The historical 3.0 masking recipe on rebuilt data remains a separate reproduction question. Never vary its coefficient inside the placement comparison.

## 8. Evidence map and reference checks

**Checks run for this revision.** The companion `rico_neighborhood_checks.py` compared dense and sparse cross-entropy and gradients on a deterministic CPU fixture to 1e−12 tolerance. Changing one hidden response left that anchor’s raw leave-one-out embedding unchanged but changed its logits by up to 4.213114. The shared mask eliminated the change on the fixture. A visible control still changed the result. The combined gradient budget and isolated final-projection conflict checks passed.

On the actual rebuilt FIT tensor, the CPU check found zero ties at the 96th/97th boundary. It recomputed terminal cross-entropy for all six saved rebuilt projections to within **4.30 × 10⁻⁶** of the archived GPU values. This checks scalar losses at step 180. It does not establish bitwise identity of all GPU target entries or correctness of the proposed training integration. Run the script without arguments for the toy checks or add `--archive "$HOME/Library/Application Support/RICO"` for the trusted archive. It requires Python 3.11+, PyTorch and NumPy.

| Evidence | Location |
|---|---|
| Original protocol and five-reviewer findings | v1 protocol · Review |
| Archived intervention | Replay report · Evidence archive |
| Family64 comparison | [Rebuilt and historical scores](https://github.com/pvd232/rico-rebuild/blob/5df7de1e722f9d28222177652b7d4ff73fc3b964/experiments/rr_prior_comparison_1221/REPLAY.md) · [Verification](https://github.com/pvd232/rico-rebuild/blob/5df7de1e722f9d28222177652b7d4ff73fc3b964/experiments/rr_prior_comparison_1221/RECEIPTS.md) |
| GNN and genuine isolates | [Experiment](https://github.com/pvd232/rico-rebuild/blob/a9a2cfc7f6a363609c47d14d177b5e58d03d619b/experiments/mil_residual_20261221/joint_node/README.md) · [Per-gene results](https://github.com/pvd232/rico-rebuild/blob/a9a2cfc7f6a363609c47d14d177b5e58d03d619b/experiments/mil_residual_20261221/joint_node/paired.csv) |
| Existing code | [Query and graph](https://github.com/pvd232/rico-rebuild/blob/a9a2cfc7f6a363609c47d14d177b5e58d03d619b/src/rico/domain/mil/graph_encoder.py) · [Donor masking](https://github.com/pvd232/rico-rebuild/blob/a9a2cfc7f6a363609c47d14d177b5e58d03d619b/src/rico/domain/mil/graph_neighborhoods.py) · [Context](https://github.com/pvd232/rico-rebuild/blob/a9a2cfc7f6a363609c47d14d177b5e58d03d619b/src/rico/domain/mil/context.py) |

The executed recipe takes precedence over generic configuration labels. Under the Mac archive root, consult `string112-1221-2106/frozen/arm/{raw_fit,step_layers,step_patch,wide,final_fit}.py`, generated `worker/results/direct_123464/fit.tar.zst`, each seed’s `metrics.tar`, and `neighborhood180-replay-1221/{projection,train180,replay180,score}.py`. The rebuilt STRING scoring receipt is `01MADA2M1MNANJXDT1RC1P3G09`. FIT response-data SHA-256 is `7dab1ba94a31e0e93893df8b750907ad81213156ca7d743eb924b985aa9688d0`. Replay ZIP SHA-256 is `24904bee8178bec9cf04733af5f93b60d3f4ea1344bfee116e9b834a83e9374e`.
