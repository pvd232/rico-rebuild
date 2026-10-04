# Direct MIL loss contract and bounded experiment plan

Status: formal specification of the existing objective and the bounded diagnostic protocol authorized for this study. Training results and any accepted revisions belong in the separate chronological experiment journal. A result is not verified until its numerical, source, input and replay checks pass.

## Scope and source binding

This audit covers the complete trainable intervention encoder and student retrieval computation. The single-cell teacher, donor response coefficients, predicted Control64, response decoder and correction are frozen inputs. It does not trace training that originally produced those inputs, nor claim joint teacher–student optimization.

The examined training sources are [direct_mil_intervention_model.py](../src/rico/experiments/direct_mil_intervention_model.py) (SHA256 `cf7c639c1986459c88360c0529227675b1d352403b1fe76ecd440ea7042c5091`) and [direct_mil_intervention_panel.py](../src/rico/experiments/direct_mil_intervention_panel.py) (SHA256 `918eabc963328cb102f44577e1bccec3e8805561c8160c07c57a9eb179fbc9bc`), mirrored in `audit_code/`. Supporting reads cover `direct_mil_sparse_hetero_panel.prepare`, `direct_mil_context_repair_panel.full_ag`, `direct_mil_unified_encoder_panel.prepare/retrieval_logits`, `direct_mil_1500_clean_recovery.rowcorr_t`, and the response bundle writer in `response_targets.py`. Runtime provenance must bind the imported source files, not infer equivalence from their names.

## Variables and fixed inputs

| Symbol | Meaning |
|---|---|
| \(\mathcal F,\mathcal T,\mathcal H\) | FIT, TUNE and previously observed development HOLD perturbation sets. They contain distinct perturbation identities. |
| \(n=1427\) | Number of FIT perturbations and frozen retrieval donors. |
| \(N=2057\) | Total graph nodes across the three splits in the initial experiment; verify actual runtime axes. |
| \(p\), \(j\), \(g\) | A query perturbation, FIT donor perturbation, and graph gene node, respectively. |
| \(K=210\), \(G=5000\), \(h=128\) | Response coefficient dimension, scored gene dimension and student identity dimension. |
| \(E_g\) | Available AlphaGenome vectors and masks for gene \(g\); four blocks, normalized using observed FIT rows only. |
| \(\mathcal A\) | Fixed typed graph: PPI, GRN, reverse GRN, GO and DepMap edges. Edge topology is not learned. |
| \(c_p\in\mathbb R^{64}\) | Frozen predicted Control64 probabilities for perturbation \(p\), available with the same inference semantics on each split. |
| \(\theta_E\), \(\theta_Q\) | All trainable encoder/readout parameters and student query MLP parameters, respectively; \(\theta=(\theta_E,\theta_Q)\). |
| \(z_p\in\mathbb R^h\) | Learned perturbation identity returned by `Model.encode`. |
| \(q_p\in\mathbb R^h\) | Normalized student query returned by `Model.query`. |
| \(k_j\in\mathbb R^h\) | Frozen, normalized single-cell teacher key for FIT perturbation \(j\). No TUNE teacher keys are exposed by the current loader. |
| \(v_p\in\mathbb R^K\) | Observed response coefficient target for a FIT or TUNE perturbation. FIT targets also form retrieval memory. |
| \(D\in\mathbb R^{G\times K}\) | Frozen response decoder. |
| \(s_p\in\mathbb R^G\) | Frozen additive correction computed from predicted control state; FIT correction has an in-sample regression caveat. |
| \(y_p\in\mathbb R^G\) | Observed global-control expression delta used for reported Pearson Delta. |
| \(\widehat v_p,\widehat y_p\) | Predicted response coefficients and predicted global-control delta. A hat means a prediction. |

Fixed graph covariates include TUNE/HOLD nodes. Thus graph processing is transductive with respect to these unlabeled covariates; no held-out response labels enter graph features or donor memory. FIT response supervision may affect parameters through graph paths involving held-out nodes' fixed covariates. This is different from training on held-out outcomes.

## Forward computation and loss

Write the implemented encoder as \(z_p=f_{\theta_E}(p,E,\mathcal A,c)\), where \(E\) and \(c\) denote all graph features and controls. In the early arm, the target intervention is propagated before graph-difference readout; in the late arm it is inserted afterward. Basal graph context enters both arms. Attention weights are conditioned on basal features and shared across perturbation targets; intervention values change, attention kernels do not.

For a vector \(x\), define \(\nu(x)=x/\max(\|x\|_2,10^{-12})\). The student is \(q_p=\nu(Q_{\theta_Q}([z_p;c_p]))\), where \([z_p;c_p]\) denotes concatenation and \(Q\) is the student MLP. The code normalizes its already normalized query again when building logits; the exact runtime contract retains that operation.

For query \(p\) and eligible donor \(j\), the scorer, donor weights and predictions are

\[
a_{pj}=5\,\nu(q_p)^\top k_j+4\,\nu(z_p)^\top\nu(z_j),\qquad
w_{pj}=\frac{\exp(a_{pj})}{\sum_{u\in\mathcal D_p}\exp(a_{pu})},
\qquad
\widehat v_p=\sum_{j\in\mathcal D_p}w_{pj}v_j,
\qquad
\widehat y_p=D\widehat v_p+s_p.
\]

Here \(\mathcal D_p=\mathcal F\setminus\{p\}\) for FIT and \(\mathcal D_p=\mathcal F\) for TUNE/HOLD. The sum index \(u\) denotes an eligible FIT donor. FIT self-exclusion is implemented by a negative-infinity diagonal mask before softmax. Both constants, 5 (inverse temperature 0.20) and 4 (identity similarity weight), remain fixed in the first loss study.

For two length-\(d\) vectors \(x,t\), define their centered vectors \(x^0=x-\overline x\mathbf1\), \(t^0=t-\overline t\mathbf1\), where the overbar is the mean across coordinates and \(\mathbf1\) is the all-ones vector. The coefficient correlation used during training is

\[
\rho_c(x,t)=\frac{(x^0)^\top t^0}{\max(\|x^0\|_2\|t^0\|_2,10^{-8})}.
\]

Define \(\operatorname{cos}_8(x,t)=x^\top t/[\max(\|x\|_2,10^{-8})\max(\|t\|_2,10^{-8})]\), matching the per-vector epsilon convention of `F.cosine_similarity`. The three existing raw FIT terms and weighted total are

\[
L_M=\frac1{nK}\sum_{p\in\mathcal F}\|\widehat v_p-v_p\|_2^2,\qquad
L_C=1-\frac1n\sum_{p\in\mathcal F}\rho_c(\widehat v_p,v_p),\qquad
L_I=1-\frac1n\sum_{p\in\mathcal F}\operatorname{cos}_8(q_p,k_p),
\]
\[
L(\theta;\lambda)=\lambda_M L_M+\lambda_C L_C+\lambda_I L_I,
\qquad (\lambda_M,\lambda_C,\lambda_I)=(1,0.2,1).
\]

Here \(L_M\) is coefficient mean squared error, \(L_C\) is coefficient correlation loss, \(L_I\) is teacher identity loss, and \(\lambda\) is the tuple of their scalar weights. Perturbations receive equal weight, irrespective of their original cell counts. Single-cell information enters through the frozen teacher keys and memory construction; these loss terms are not averaged over newly ingested cells.

The optimizer is AdamW, learning rate 0.001, decoupled weight decay 0.0001 and global gradient norm clipping at 5. Weight decay is an optimizer transformation, not a fourth term silently added to the displayed objective. Adam moments, clipping and weight decay mean that actual parameter updates cannot be uniquely divided into independent additive updates attributable to the three losses.

## What is supervised on each split

| Quantity | FIT | TUNE | HOLD |
|---|---|---|---|
| Coefficient MSE and correlation | Optimized; FIT donor diagonal excluded | Read-only against `coefficient_targets_tune`; verify bundle keys, hashes and perturbation ordering | Not assumed available |
| Teacher identity | Optimized against frozen FIT keys | `null` / unavailable; do not report a fictitious total loss | Unavailable |
| Weighted response subtotal \(\lambda_M L_M+\lambda_C L_C\) | Logged | Logged with its own label | Not assumed available |
| Full three-term objective | Logged and optimized | Unavailable with current teacher-key contract | Unavailable |
| Global gene Pearson Delta | Diagnostic; fixed FIT correction was fitted in-sample | Checkpoint and candidate selection only | Report only after selection is frozen |

TUNE response terms use the same formulas with the mean taken over the number of TUNE query rows, not the FIT count \(n\). TUNE/HOLD labels never contribute an applied optimizer gradient. A separately declared read-only metric-gradient diagnostic is not a training update and must not be used to modify parameter gradients. The first pass requires FIT term gradients and TUNE scalar curves; TUNE teacher fitting is outside this protocol.

Training correlation and reported gene Pearson Delta are different functions on different coordinates. The coefficient objective acts on 210 response coordinates, whereas reported PD acts after the 5000-gene decoder and additive correction. MSE additionally penalizes amplitude; Pearson correlation primarily measures centered direction. Improvement in the coefficient objective does not imply improvement in gene PD.

The examined local `metrics.py::pearson_rows` mirror centers each gene vector in float64 and divides by the product of centered norms **plus** \(10^{-8}\), rather than clamping that product as the coefficient loss does. Its SHA differs from the older loader's pinned metrics source, so the runtime imported evaluator must be inspected and bound before declaring exact parity. Any future gene-PD loss must name its evaluator, dtype, reduction, epsilon and correction semantics explicitly. Such a term is not part of the present baseline.

## Gradient accounting across the trainable computation

Solid arrows below show value flow. The dashed arrow restores the encoder derivative across the deliberately detached identity cache; it is essential to complete the training graph. The same restoration applies at the shared graph-context cache inside the encoder. Constants have no applied parameter gradients. TUNE follows the inference graph with FIT donors and has no optimizer edge.

```mermaid
flowchart TD
    F["Frozen AG, graph, Control64"] --> E["Trainable encoder and graph-difference readout"]
    E --> Z["Cached identity leaf: all FIT identities"]
    Z --> Q["Trainable student query MLP"]
    F -->|"Control64 only"| Q
    Z --> S["Query/donor scorer and FIT self-mask"]
    Q --> S
    K["Frozen FIT teacher keys"] --> S
    Q --> I["Teacher identity loss"]
    K --> I
    S --> V["Softmax-weighted response prediction"]
    M["Frozen FIT response memory"] --> V
    V --> R["MSE and selected response correlation"]
    M --> R
    R --> L["Weighted FIT total"]
    I --> L
    Z -. "Recomputed encoder VJP" .-> E
```

For candidate B, the response-correlation node additionally applies the frozen decoder to prediction and target. Scored gene PD additionally applies the fixed correction and compares against global-control truth; it is a recorded metric, not an optimized node in these three variants. The diagram groups trainable submodules for readability; the inventory below covers them separately.

| Trainable block | Forward role and expected loss path |
|---|---|
| Four AG adapters and feature fusion | Initialize graph nodes; receive response and teacher gradients through basal graph context and target initialization |
| Per-layer, per-relation source/target attention, scoring vectors, value maps, relation gates and normalization | Construct shared basal graph context; early arm also propagates intervention values |
| Intervention MLP | Combines target's initial node state and predicted control; influences target signal and identity |
| Node/control readout maps, pooled output map and identity scale | Convert graph change to the identity used by both scorer branches |
| Student query MLP | Maps identity plus control to teacher-key space; receives all three loss terms through the query path |
| Frozen keys, coefficients, controls, topology, normalizers, decoder and correction | Constants; no updates or hidden refitting |

Every trainable named parameter must appear exactly once in the diagnostic parameter inventory; aggregate block numbers must sum over that inventory. The inventory records whether a gradient is disconnected (`None`), connected but exactly zero, or finite and nonzero. A structural zero can be correct: a relation with no applicable edges has no corresponding attention effect. Zero at one checkpoint is not proof that a feature is never used.

The response terms reach the encoder twice: through the query identity and through every FIT donor identity in \(4\nu(z_p)^\top\nu(z_j)\). Frozen teacher keys are a separate donor representation. For each response term, diagnostic copies of query and donor identity leaves can isolate these roles. At the shared identity boundary, their gradients must add to the unsplit gradient. Teacher identity loss has no donor-role path. These diagnostic detachments must never be carried into training.

For loss term \(t\in\{M,C,I\}\) and parameter block \(b\), define \(g_{t,b}=\nabla_{\theta_b}(\lambda_tL_t)\); \(\theta_b\) is the vector of all parameters in block \(b\). Let \(g_b=\nabla_{\theta_b}L\). At diagnostic checkpoints, record raw and weighted scalar terms, \(\|g_{t,b}\|_2\), \(\|g_{t,b}\|_2/\sqrt{d_b}\) (gradient RMS over the block's \(d_b\) scalar parameters), and pairwise gradient cosines. A cosine is undefined, and reported `null`, if either vector has zero norm.

Also record each term's dot product with the total gradient, \(g_{t,b}^\top g_b\), and, when \(\|g_b\|_2>0\), its signed projection share \(g_{t,b}^\top g_b/\|g_b\|_2^2\). Shares sum to one if gradients add exactly; a negative share denotes local opposition and shares need not lie in [0,1]. They describe raw gradient geometry, not a causal percentage of model performance or of the AdamW update.

Check the identity \(g_b=\sum_tg_{t,b}\) before clipping. Report maximum absolute and norm-relative residuals, with explicit near-zero handling. Distinguish mathematically missing paths from floating-point tolerance failures. A second check compares query-role plus donor-role identity derivatives against the unsplit derivative. Term-level gradient norms alone cannot reveal cancellation; pairwise cosines and sum residuals address that omission.

The implementation caches all FIT identities, differentiates the global retrieval objective at those leaves, recomputes encoder chunks, accumulates shared-context vector–Jacobian products, and traverses the original shared graph once. Detaching the computational boundary saves memory without approximating the derivative only if all boundary derivatives are restored. Direct-versus-cached gradients and one optimizer update must agree on a small graph fixture, including every trainable parameter. A visualization of one detached graph alone cannot establish this; document the bridge explicitly.

## Numerical gate and finite experiment budget

The original early model failed its declared internal replay threshold. Before any new loss comparison, qualify a separately versioned, same-algebra graph operator against a small CPU reference, direct gradients, cached gradients, null intervention, edge direction and repeated fixed-state execution on the L4. Dense storage and aggregation of the same attention operator are numerical implementation changes, not new biological relations. If the new implementation uses dense masked softmax in place of edge-wise segmented softmax, prove duplicate-edge and zero-incoming-edge handling and compare forward and backward results at declared tolerances. Equivalent real-number algebra need not produce bitwise-equivalent float32 arithmetic or an identical optimization trajectory. All loss variants therefore use the newly qualified operator and fresh matched initializations. Preserve the original failed snapshot and thresholds. Passing a replacement implementation does not retroactively verify the earlier run.

The schedule is one stable early baseline, two isolated loss revisions, and at most one paired baseline/winner confirmation with a second seed: at most five 64-full-FIT-update fits. One update sees all 1427 FIT queries and all eligible donors; call it a full-FIT update, not a historical minibatch epoch. Keep architecture, scorer, features, teacher, memory, control, decoder, correction, initialization and optimizer fixed within each seed. No simultaneous attention, dimension, sparsity or topology search is included.

At initialization and after every update, log full FIT/TUNE scalar response terms, the valid FIT full objective, reported gene PD and the optimizer step number. Raw terms remain available under every weighting. At steps 0, 8, 32 and 64, log FIT parameter-level term-gradient reach, block norms/cosines/projections, query/donor accounting and additivity checks. At steps 0 and 64, obtain separately labeled TUNE response gradients solely for diagnosis: they must not change parameters, optimizer moments, counters, RNG state or the next applied FIT gradient. Keep graph features, retrieval, differentiation and reductions on GPU; copy only compact reports and required checkpoints to CPU. No full per-cell ingestion is needed because the teacher is frozen.

The three functional forms are fixed before training: baseline \(L_M+0.2L_C+L_I\); candidate A \(L_M+0.2L_C+0.2L_I\); candidate B \(L_M+0.2L_G+L_I\). The new symbol \(L_G\) denotes correlation loss after decoding predicted and target response coefficients into the same matched-response gene space:

\[
L_G=1-\frac1n\sum_{p\in\mathcal F}\rho_c(D\widehat v_p,Dv_p).
\]

Thus candidate A changes only the teacher weight; candidate B changes only the coordinate space of the correlation term. Candidate B uses the same product-of-norms clamp at \(10^{-8}\) and equal perturbation reduction as \(L_C\). Its target is the decoder projection \(Dv_p\), not the full observed matched response and not global-control truth. The additive correction \(s_p\) is absent from both sides of this term; this isolates response geometry without exploiting the in-sample FIT correction. It is a step toward metric alignment, not identical to optimizing reported global PD. All runs log both \(L_C\) and \(L_G\), regardless of which is optimized.

Candidate A is motivated by the earlier identity-output teacher-to-response gradient norm ratio of 5.78. That earlier observation is not a parameter-level proof of harmful dominance; the new baseline checks its magnitude, direction and persistence. Candidate B is motivated by coefficient correlation's dependence on arbitrary coordinate conventions. For a concrete counterexample let prediction \(x=(1,0,0)^\top\), target \(t=(0,1,0)^\top\), and orthogonal sign-change matrix \(R=\operatorname{diag}(-1,1,1)\). Then \(\rho_c(x,t)=-1/2\), while \(\rho_c(Rx,Rt)=+1/2\); Euclidean prediction error is unchanged. With the equivalent decoder \(D'=DR^\top\), both decoded prediction and target are unchanged because \(D'Rx=Dx\) and \(D'Rt=Dt\). Consequently decoded gene correlation is invariant to that coordinate change. Even an SVD sign convention can affect coefficient correlation. This mathematical fact does not establish that it caused the observed transfer failure.

Run baseline, then A, then B under seed 123460. After the baseline, append its diagnostic evidence and the still-fixed candidate hypotheses to the journal. Do not change the registered candidates in response to intermediate candidate scores. Select each run's best TUNE checkpoint among updates 8, 16, 32 and 64, breaking ties in favor of the earlier update. Select the candidate with the larger improvement over the selected baseline; break candidate ties in favor of A. A candidate must improve TUNE PD by at least 0.003 to trigger confirmation. This is a declared practical threshold, not a p-value or a proof of improvement.

Confirmation trains that candidate and baseline under seed 123461 with the same procedure. A positive conclusion requires at least 0.003 improvement over its matched baseline on each of the two seeds, plus all numerical gates. Otherwise retain the baseline and report the failed or inconsistent comparison. If neither first-seed candidate reaches 0.003, stop after three fits. If numerical gates fail, stop the comparison and document the failure; a limited numerical repair must be separately reviewed before restarting. No open-ended loss search is authorized by this protocol.

HOLD scores are produced only after that run's choices are saved; already observed HOLD remains a development set and must not become a new selection or confirmation rule. Report HOLD after each frozen selection, as requested, with candidate A/B still fixed in advance. Report both seed effects and perturbation-level uncertainty; two seeds do not provide a precise estimate of seed variability. A bounded negative conclusion is “these loss revisions did not improve this encoder under this schedule.” A successful conclusion is “this tested functional form improved the stated criterion under these checks.” Neither establishes global optimality, universal failure of AG/graph priors, or a complete loss landscape. Experimental success does not automatically replace the retained production model.

## Persisted report schema

The following semantic fields are required; the implementation may nest them differently if its mapping is documented. Use valid JSON numbers and `null`, not NaN or Infinity.

| Artifact | Required content |
|---|---|
| Policy receipt written before training | Schema version, source commit/hash map, input hash map, numerical operator, architecture/scorer/optimizer constants, seeds, 64-update cap, gradient/checkpoint schedules, candidate equations and weights, 0.003 threshold, tie rules, HOLD policy and maximum five fits |
| Per-update scalar record | Run ID, source commit, variant, seed, completed update, pre/post-update convention, active weights, FIT/TUNE row counts, raw MSE/coefficient-correlation/projected-gene-correlation terms, teacher loss or `null`, weighted active terms, FIT total, TUNE response subtotal, TUNE total `null`, FIT/TUNE PD, FIT correction caveat, elapsed time and peak GPU memory |
| Gradient checkpoint | Variant/seed/update/split, parameter inventory and block membership, gradient-presence status, raw and weighted norms/RMS, pairwise cosines and dot products, signed total projections, additivity residuals/tolerances/pass state, query/donor role decomposition, raw total norm, clipping factor and parameter-state immutability receipt |
| Selection receipt | All eligible TUNE scores, selected update and source checkpoint/hash, tie handling, per-run choice frozen before HOLD access, first-seed candidate improvement, confirmation decision and fixed reason |
| Result record | Selected FIT/TUNE/HOLD metrics, per-perturbation scores, seed effects, uncertainty method and limitations, measured diagnostic interpretation, passed/failed verification fields, retained model decision |

Per-update measurements must refer to a single parameter state: either evaluate all displayed quantities after the update, or clearly separate the optimized pre-update loss from post-update evaluation. A mixture of these without labels can create a false loss/PD discrepancy. Record raw-gradient diagnostics before clipping and optimizer transformations. Store complete parameter inventories once per architecture and reference their hash from later checkpoints if that avoids duplication.

## Journal and review requirements

Each journal entry records its timestamp; exact hypothesis; functional form and weights; source commit and hashes; input identities; split and optimization budget; independent review receipt; numerical gates; run IDs; observed scalar/gradient changes; selected checkpoint; TUNE and post-selection HOLD; inference versus measured fact; and the next decision. Append revised equations and reasons for changes instead of overwriting the previous loss definition. A failed run or failed gate remains visible. Link concise observations to the underlying machine-readable curves and checkpoint diagnostics.

Independent review must check source-to-equation agreement, all reduction and epsilon conventions, frozen boundaries, query/donor gradient paths, cached-gradient reconstruction, parameter inventory completeness, TUNE label handling, parameter/optimizer immutability during diagnostics, and decision-receipt enforcement. Positive gradient coverage alone is not approval. At least one counterexample must expose a dropped donor path or term-reduction mismatch in the diagnostic fixture. Review and documentation changes are committed and pushed with their source snapshots.

## Why these diagnostics are appropriate

[PyTorch autograd mechanics](https://docs.pytorch.org/docs/2.14/notes/autograd.html) explains the executed operation graph and reverse chain rule; [torch.autograd.grad](https://docs.pytorch.org/docs/2.14/generated/torch.autograd.grad.html) is the API for obtaining derivatives with respect to chosen tensors. This supports tracing each term into the actual parameter blocks and checking recomputed derivative bridges.

[GradNorm, Chen et al. 2018](https://proceedings.mlr.press/v80/chen18a.html) studies balancing tasks through gradient magnitudes. [PCGrad, Yu et al. 2020](https://arxiv.org/abs/2001.06782) studies conflicting task-gradient directions. They motivate measuring scale and alignment separately. They do not show that equalizing these three RICO terms, projecting their gradients, or adopting either optimizer will improve held-out perturbation prediction. This study first measures and tests simple isolated revisions; it does not silently add those methods.

Per-term learning curves and gradient diagnostics are established tools. Exhaustively mapping a nonconvex neural network's global loss landscape is not a feasible promise. The concrete deliverable is complete accounting of the declared objective and trainable parameter routes at specified checkpoints, plus controlled evidence for or against a finite family of revisions.
