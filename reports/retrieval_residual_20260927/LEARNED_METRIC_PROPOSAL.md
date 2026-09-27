# Proposal: learn a unified retrieval metric

The proposed next experiment changes the retrieval geometry, while preserving raw FIT donor values and the teacher/student foundation. It does not add a coefficient correction head. No new training has been launched for this proposal.

## What the fixed score supplies

The current score is 5*cos(q_p,k_j) + 4*cos(f_p,f_j), where q is the student query, k is a frozen teacher key, and f is normalized Family64. Softmax therefore multiplies two positive factors: exp(5*cos(q,k)) and exp(4*cos(f,f)). The second factor is a prior over donors based on Family64. It changes donor ordering as well as concentration.

Family64 already enters the student. Its separate score nevertheless supplies a donor geometry that the fixed teacher keys need not represent. The previous warm-start panel changed the query and temperature but left these keys fixed. It was not a test of jointly learning query and donor geometry.

The new [geometry diagnostic](family_geometry_diagnostic.json), reproduced by [this script](diagnose_family_geometry.py), centers score rows to remove softmax-invariant offsets and projects Family64 scores onto the centered teacher-key column space. About 19.65% of centered Family64 score energy on HOLD is outside that span (19.08% FIT; 19.64% TUNE). This is not an explained-performance fraction. It shows that unrestricted query changes alone cannot reproduce the full old scorer with these fixed keys. Different donor weights could still produce equally good responses.

The earlier panel also found more diffuse retrieval without the Family64 term: effective donor count 645 after adaptation versus 215 for the frozen model. Temperature affects concentration but cannot change donor ordering at a fixed query. Entropy-matched retrieval without Family64 would help separate these effects.

## One learned metric with exact baseline initialization

For unit-normalized q128, k128 and f64, form u_p=concat(q_p,f_p), v_j=concat(k_j,f_j). Define:

- Q_p = normalize(W u_p)
- K_j = normalize(W v_j)
- score(p,j) = dot(Q_p,K_j)/tau
- predicted_coefficients(p) = sum_j softmax_j(score(p,j))*c_j

Initialize W as diag(sqrt(5)*I128, 2*I64), and tau=1/9. Each unnormalized vector then has norm 3, so the new score equals the original 5*cos(q,k)+4*cos(f,f), up to floating-point error.

Simply freezing this concatenation would only rewrite the old heuristic. The substantive change is to train the shared projection and temperature, allowing the importance and interactions of response and descriptor coordinates to change. Donor keys are transformed by the same live trainable projection; the observed-response teacher can remain frozen. Gradients must reach the donor-side projection as well as the query side.

Start at 192 dimensions to preserve the old scorer exactly. Compressing to 128 is a separate ablation. Retain original donor values, decoder, graph topology, self-exclusion, upstream descriptors, scoring population, readout and student losses for the first comparison. Keep identity matching on the original q128 and teacher k128, not between incompatible 192D and 128D representations.

## Bounded comparison

1. Learn only two positive score scales initialized at 5 and 4. This tests calibration; it is not full unification.
2. Learn the shared metric and positive temperature with the original student frozen.
3. Learn that same metric jointly with the student.

Every arm starts from the same frozen prediction function; verify score and prediction parity before fitting. Use FIT self-excluded response supervision, checkpoint at 1/2/4/8 additional epochs, and report HOLD and TUNE alongside donor concentration, neighborhood changes and per-term FIT losses. For the metric arms, use a constrained or strongly regularized update to limit overfitting on 1,427 FIT perturbations.

The first objective is to preserve the frozen score with a trainable unified metric. Further experiments can replace Family64 inputs with other biological encodings or train the upstream descriptor encoder; those changes are separate from removing the fixed additive similarity rule. No inference ensemble or unconstrained coefficient correction is proposed.
