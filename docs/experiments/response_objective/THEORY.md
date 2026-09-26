# Equations and executable boundaries

## Coefficient meaning

Let M_i be a transport-matched control profile, V_i the observed treated-minus-M_i
effect, B the saved 5000-by-210 decoder and B0 its gene-centered columns. The
observed effect coordinates approximate V_i through B. The legacy control
coordinates instead project M_i through B0. Calling both "response" erased the
scientific distinction. A response-bearing donor key should begin with the effect;
control coordinates can only be evaluated as a separately named contextual input.
This defines meaning, not a theorem that an observed-effect key must score higher.

For each 210-dimensional source A, the key is R_i = .2 (A_i P - mu) / sigma,
where P is its FIT-only uncentered 64-component SVD projection; mu and sigma are
FIT column moments. A new P requires a freshly trained encoder or an explicitly
trained adapter. An old encoder and a new arbitrary basis cannot be interchanged.

## Scalar losses, independent of donor key source

q_i = E_phi([0,0,F_i]); k_j = E_phi([0,R_j,F_j]); S_ij = q_i^T k_j.
P_ij = softmax_j(S_ij/.041), j != i for FIT. T is a detached response-derived
teacher. C is always the observed-effect coordinate matrix for reconstruction.

L_KL = (1/n) sum_ij T_ij log(T_ij/P_ij).
L_C = ||P C_FIT - C_query||_F^2 / (n*210).
L_M = ||P V_FIT - V_query||_F^2 / (n*5000).
L_R = mean_i [1 - corr(P_i V_FIT + s_hat_i, Y_i)].
L_D = mean_i [1 - corr(W_i(S;policy) V_FIT + s_hat_i, Y_i)].
L_total = lambda_KL L_KL + lambda_C L_C + lambda_M L_M + lambda_R L_R + lambda_D L_D.

The factory `objectives.loss_terms` implements these five terms. `LossWeights`
provides machine-readable meanings. Stage 1 uses weights (1,0,0,0,0): four measured
terms are inactive diagnostics. In the preceding graph-continuation experiment,
L_ID = mean_FIT ||delta_identity||^2/1.4^2 was additionally active at weight .1.
It is absent here because the shared identity is fixed, not because it was silently
removed from a matched graph experiment. AdamW decay is not a scalar loss term.

`study.forward_trace`: both shared-encoder paths and input sensitivities.
`tracing.graph_record`: complete executed operator graph and all loss roots.
`tracing.derivative_ledger`: raw/weighted derivatives for each term at every
parameter and named activation. `study.observe`: same-state FIT/TUNE values.
`study.run_one`: only FIT L_total calls backward/optimizer.step.

For constant lambdas, grad L_total = sum_m lambda_m grad L_m. Norms of these
vectors do NOT add: squared norm includes cross-terms, 2 lambda_a lambda_b g_a^T g_b.
Thus negative gradient cosine means local opposition, not a unique causal blame
assignment. The AdamW update also depends on accumulated moments and clipping;
it cannot be allocated by pretending each raw gradient is an independent update.
A separate TUNE autograd.grad computes diagnostic derivatives without accumulating
optimizer gradients or changing weights. Observer-on/off parity is tested.

## Coordinate geometry

For row-coordinate error e and decoder B, decoded squared error is e (B^T B) e^T.
Centering genes uses H = I - 11^T/d, so decoded Pearson uses the metric G = B^T H B:

corr(c_i B^T, c_j B^T) = c_i G c_j^T / sqrt[(c_i G c_i^T)(c_j G c_j^T)].

This is not Pearson across arbitrary coefficient coordinates. Under orthogonal
basis changes C'=C Q and B'=B Q, decoded profiles and the G-metric stay unchanged;
coordinate-wise mean centering generally does not commute with Q. The sign-flip
counterexample is both unit tested and evaluated on the actual data.

Raw donor values have residual error: V = C B^T + E. Therefore full prediction
error includes (P C - C_query) B^T + (P E - E_query), and global scoring also
includes the shift error. A decoder-Gram coefficient objective is exact for the
reconstructed part, not automatically for the full observed expression target.
This is why L_M and L_R are measured using actual donor values, not inferred from
coefficient loss alone.

## What the study can establish

Training/validation curves and per-term gradient diagnostics are established tools;
this protocol is our controlled use of them, not an established universal recipe.
PyTorch autograd exposes the required graph/gradient interfaces. GradNorm studies
loss-gradient magnitude as an optimization signal. Li et al. visualize local
loss geometry; neither source implies an exhaustive global landscape can be
obtained by logging a finite training trajectory.

A negative stage means no practically supported improvement within its declared
cohort, representation, optimizer and budget. A selected loss is an empirically
supported local design, not a proof of global optimality. Repeated TUNE/HOLD
inspection is developmental selection; confirmation needs additional independent
splits or resampling before a generalization claim.

Sources: PyTorch autograd and AdamW 2.14 documentation; Chen et al., GradNorm
(ICML 2018); Li et al., Visualizing the Loss Landscape of Neural Nets (NeurIPS
2018); Cawley and Talbot, JMLR 2010, model-selection overfitting. TxPert section
4.1 provides a contrasting direct-expression MSE objective. The supplied graph
specification sections 44–46 require declared prediction losses and end-to-end
parameter gradients; its shared-identity addendum keeps the Hopfield adapter
separate. These are distinct formulations, not interchangeable implementations.

## Research loss v1 after the registered geometry test

The selected current research hypothesis keeps observed-effect donor keys and
sets T_ij = softmax_j(corr(C_i B^T, C_j B^T)/0.0456579001). FIT self donors are
excluded. The temperature was chosen using FIT teacher entropy, not response
accuracy or TUNE labels. The model distribution remains softmax(S/.041).
All auxiliary scalar weights remain zero. This changes the meaning of the KL
reference, not its arithmetic reduction. teacher_geometry.teacher implements it.
Measured-gene Pearson was a separate negative comparator, not silently omitted.

### Primary source links

- PyTorch autograd.grad: https://docs.pytorch.org/docs/2.14/generated/torch.autograd.grad.html
- PyTorch AdamW: https://docs.pytorch.org/docs/2.14/generated/torch.optim.AdamW.html
- Chen et al., GradNorm: https://proceedings.mlr.press/v80/chen18a.html
- Li et al., loss landscape visualization: https://arxiv.org/abs/1712.09913
- Cawley and Talbot, model-selection bias: https://jmlr.org/papers/v11/cawley10a.html
- TxPert v1, sections 2.1 and 4.1: https://arxiv.org/abs/2505.14919

## Conditional cross-fitting and the residual donor path

For fixed prior design X, whitened response targets T and ridge penalties Lambda,
let Xc and Tc denote their column-centered versions. The ridge prediction is
Fraw = H T, with H = 11^T/n + K(I+K)^(-1) and K = Xc Lambda^(-1) Xc^T.
The leave-one-out prediction is (Fraw_i - H_ii T_i)/(1-H_ii). This deletes the
direct self-target effect from the regression, conditional on fixed design,
response-coordinate transform and normalization. It is not nested cross-fitting
of every supervised preprocessing operation. An explicit deletion refit verifies
this identity in the executable tests and at extreme leverage rows in the data.

For a five-fold split, fit ridge on the complement of each fold and generate
that fold's query features. The query-only experiment keeps the original donor
identities. Those donors still depend on the query target through H_ji T_i.
The stronger fold-bank experiment therefore generates every donor identity using
the SAME complement-fitted ridge for queries in that fold. A single shared encoder
then learns all query/fold pairs. At deployment, one all-FIT ridge and one encoder
are used. Fixed coefficient SVD/normalization remain a declared residual boundary.

## Registered direct-response loss test

Loss v2 adds lambda times matched_gene_mse to the decoded-effect-neighborhood KL.
At canonical initialization only, lambda = a ||grad KL|| / ||grad MSE||, a in
{0.1, 1.0}; both norms are measured using FIT, then frozen. This convention sets
an initial scale, not automatic gradient balancing or a guarantee of later balance.
The observer independently differentiates the actual weighted scalar and checks
it against the sum of weighted term derivatives. Floating-point cancellation is
reported as a normwise residual. The direct composite gradient remains the
reference for the actual backward pass. FIT/TUNE KL and TOTAL gradient alignment
are separate fields. See J009 and J011 for verification and empirical outcomes.

## Response-strength composition and ranking reversals

The retrospective comparison holds a selected checkpoint's prediction fixed.
Write its prediction as p_i = vhat_i + shat_i. Scoring vhat_i against the same
global Y_i before shift addition isolates whether that addition creates a ranking
reversal. It is not a claim that Y_i is the observed matched-control response.
Where actual matched target V_i exists, define eV_i = vhat_i - V_i and
es_i = shat_i - (Y_i - V_i). Then global MSE = mean(eV^2) + mean(es^2)
+ 2 mean(eV * es). Pearson does not have this additive decomposition.
These identities are implemented and tested in ranking_reversal.py.

For strength bin b, let p_Tb and p_Hb be TUNE/HOLD proportions, and g_Tb and g_Hb
the corresponding mean candidate-minus-reference PD changes. The aggregate gap is
sum_b p_Hb*g_Hb - sum_b p_Tb*g_Tb. Its symmetric exact accounting is
sum_b (p_Hb-p_Tb)*(g_Hb+g_Tb)/2 + sum_b (p_Hb+p_Tb)*(g_Hb-g_Tb)/2.
These composition and within-bin terms are descriptive, not causal contributions.
The saved composition_accounting.json verifies their sum against the observed gap.
Thresholds use FIT global-response L2 quartiles, not DEG definitions or a chosen
HOLD threshold. Reweighting is a diagnostic, not the benchmark scoring rule.

strength_confirmation.py tests a predeclared weak-versus-strong contrast with
fresh inner-training/validation/confirmation splits entirely inside original FIT.
Every response-supervised feature transformation is refitted on inner training.
Zero-shift global and actual matched-target PD are distinguished explicitly. A
confirmation fold's actual response norm labels diagnostic strata only after
predictions are frozen; it never becomes an inference-time feature or loss weight.

## Radial routing: exact forward scalar, deliberately changed derivative

For N queries and G genes, x=P V and g=2(x-y)/(N G). Let x0 subtract each
prediction's gene mean and u=x0/||x0||. Split g into g_mean, g_radial and g_angular:
g_mean=row_mean(g), g_radial=<g-g_mean,u>u, g_angular=g-g_mean-g_radial.
These are cotangents at the current prediction, not three independent scalar losses.
At exactly zero prediction radius, radial=0 and the remaining centered gradient is
retained. mse_components implements this convention without changing the target.

dL/d(logits)_ij = P_ij [g_i dot V_j - g_i dot x_i]. Similarity gradients additionally
divide by the training temperature .041. Tests include FIT self-donor masking.
The mean of raw gene MSE equals mean-error squared plus (r-a)^2/G plus
2(ra-x0 dot y0)/G. Donor diagnostics obey r=(sum_j P_ij ||H V_j||)*coherence.
H centers across genes, not perturbations or response-coefficient coordinates.

The no-radial backward scalar is L_full-lambda*(<x,stopgrad(g_radial)>
-stopgrad(<x,stopgrad(g_radial)>)). Its numerical forward value remains L_full;
its derivative is intentionally not the derivative of that reported ordinary MSE.
The norm-matched control scales only the MSE gradient by
||J^T(g_mean+g_angular)||/||J^T g||, computed from FIT and detached. This can exceed
one because parameter-space components can oppose; it is not clipped silently.
The separate actual-step-norm control changes the full step learning rate after
measuring cloned AdamW updates. Record both controls rather than equating norms.

routed_state retains the ordinary five-term graph ledger and separately verifies
the actually applied vector field. train_arm updates from FIT only. local_panel
uses TUNE solely to evaluate identical-state forks; benchmark HOLD is scored only
after selections and the local gate are frozen. verify replays the saved forks.
