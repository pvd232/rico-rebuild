# Method and derivations

## Question and design

We test three possible bottlenecks: weak transmission at the first edges, deterioration over repeated updates, and loss of distinctions during process pooling. We observe depths 0, 1, 2, 4, 8 and 12 in a single rollout per query batch. The graph, update equations and fitted parameters remain fixed. The graph has 38,178 activity states, including 14,284 named process states pooled into 2,981 groups. All 2,057 perturbation identities are traced: 1,703 FIT, 82 TUNE and 272 HOLD.

Three parameter snapshots are traced: the common zero-update initialization; the propagated-real model after one full FIT pass; and the earlier trained program-real checkpoint with HOLD 0.620002. Only the zero-update snapshot supplies features for internal FIT validation. Its activity parameters have never been optimized against any response outcome. The existing process groups use graph and FIT-identity annotations, with no response labels.

## State update

Let $q$ index perturbations, $u,v$ activity states, $e$ ordinary directed edges, and $k$ propagation updates. Edge $e$ has source $u_e$, destination $v_e$, relation type $r_e$ and raw evidence weight $w_e$. Ordinary edges exclude the separately handled required-component relation. Define

$$
D_v=1+\sum_{e:v_e=v}|w_e|,
\qquad a_e=\frac{w_e}{D_{v_e}}\,\gamma_{r_e}\,g_e.
$$

$\gamma_r$ is the bounded learned relation coefficient. A known positive/negative sign is preserved, with $|\gamma_r|\leq 0.5$; unknown relations can learn either sign within the same bound. For unknown relations, $g_e$ is the source-process gain, with $|g_e|\leq1$; for the other relations it equals one.

$s_q$ is the role-weighted process-membership disruption vector. $h_q^{(k)}$ is its activity-state vector after update $k$. $m_{qv}\in\{0,1\}$ masks explicit stress activities requiring a directly knocked-down protein. Let $R_v$ be the required-component predecessors of state $v$, and

$$
C_v(h)=\min\bigl(\{0\}\cup\{h_u:u\in R_v\}\bigr).
$$

Thus required-component aggregation passes impairment; an empty predecessor set gives zero. The implemented iteration is

$$
h_{qv}^{(0)}=\tanh(s_{qv}),
\qquad
h_{qv}^{(k+1)}=m_{qv}\tanh\!\left[
s_{qv}+\rho\left(\sum_{e:v_e=v}a_eh_{q,u_e}^{(k)}+\tfrac12 C_v(h_q^{(k)})\right)\right].
$$

The scalar $\rho=0.8\,\sigma(\theta)$ starts at 0.4, where $\sigma$ is the logistic sigmoid and $\theta$ its learned parameter. The same coefficients are reused across steps and the seed is reintroduced at every step. The update models bounded activity changes; its step count is not a calibrated biological time axis.

### Stability and convergence

For fixed parameters and perturbation, tanh and the minimum operator are 1-Lipschitz in the infinity norm. Multiplication by the binary mask cannot increase that norm. Therefore the state-update map $F_q$ satisfies

$$
\|F_q(h)-F_q(z)\|_\infty\leq L\|h-z\|_\infty,
\quad
L=\rho\max_v\left(\sum_{e:v_e=v}|a_e|+\tfrac12\mathbf1_{R_v\ne\varnothing}\right).
$$

The ordinary incoming sum is bounded by $0.5\sum|w_e|/(1+\sum|w_e|)<0.5$. Hence $L<0.8$ under the implemented parameter bounds. We report the tighter coefficient-dependent value for each snapshot.

If $h_q^*$ is the fixed point and $K\geq1$, summing the geometric tail gives

$$
\|h_q^*-h_q^{(K)}\|_\infty
\leq\frac{L}{1-L}\,
\|h_q^{(K)}-h_q^{(K-1)}\|_\infty.
$$

This bound applies to the state iteration, with fixed parameters and seed. Per-query normalization and the expression decoder require separate analysis. Measured increments are float32 values, so convergence at numerical precision must be interpreted accordingly. Contraction alone does not establish that different perturbations remain distinguishable.

## Transmission and pooling measurements

We record the state norm, change from depth zero, norm on initially unseeded states, successive-update norm, and fraction of states with magnitude above 0.95. Relative norms use the initial state norm as specified in the JSON fields.

Ordinary-message cancellation is the ratio of absolute aggregated messages to the sum of absolute edge messages. A ratio near one indicates little cancellation; a small ratio indicates opposing messages.

To examine dilution by inactive predecessors, define an active source by $|h_{qu}^{(k)}|>10^{-8}$ and

$$
D_{qv}^{\mathrm{active}}=1+\sum_{e:v_e=v}|w_e|\mathbf1_{|h_{q,u_e}^{(k)}|>10^{-8}}.
$$

We average $D_{qv}^{\mathrm{active}}/D_v$ over query–destination pairs with at least one active incoming edge. This is the coefficient attenuation relative to using the active-source denominator while keeping the other factors fixed. It is a diagnostic counterfactual; no denominator is changed in this experiment.

Let $X_{qv}$ contain the named process-state activities at a chosen depth. Group $g$ has member set $G_g$, size $n_g$ and mean $Z_{qg}=n_g^{-1}\sum_{v\in G_g}X_{qv}$. We record

$$
E_{\mathrm{pool}}=
\frac{\sum_{q,g}n_g Z_{qg}^2}{\sum_{q,v}X_{qv}^2},
\qquad
S_{\mathrm{pool}}=
\frac{\sum_{q,g}\left|\sum_{v\in G_g}X_{qv}\right|}{\sum_{q,v}|X_{qv}|}.
$$

$E_{\mathrm{pool}}$ is the energy retained by the orthogonal projection onto vectors constant within each group. $S_{\mathrm{pool}}$ measures signed cancellation. Geometric loss does not by itself establish loss of response-predictive information.

Feature geometry uses mean pairwise cosine over nonzero FIT rows and centered kernel participation rank, $(\operatorname{tr}K_c)^2/\|K_c\|_F^2$, where $K_c$ is the centered FIT Gram matrix. This rank summarizes the concentration of variation; it is not the earlier entropy-based effective rank.

## Equally fitted response readouts

The feature alternatives are named process states $X$, group means $Z$, and row-normalized means $Z_q/\max(\|Z_q\|_2,10^{-8})$. At every depth we use the same centered linear kernel-ridge estimator, with $\lambda=0.01$ and all 5,000 response outputs. There is no response-basis compression or regularization search.

For a training set $T$ of $n$ identities, center features using its feature mean and divide their Gram matrix by its mean diagonal. Denote the resulting training and evaluation-to-training kernels by $\widetilde K_{TT}$ and $\widetilde K_{ET}$. If $Y_T$ contains training responses and $\bar y_T$ their mean, predictions are

$$
\widehat Y_E=\mathbf1\bar y_T^\top+
\widetilde K_{ET}(\widetilde K_{TT}+n\lambda I)^{-1}
(Y_T-\mathbf1\bar y_T^\top).
$$

All centering, scaling and response means are fitted on $T$. The primary comparison uses a fixed 80/20 split inside FIT: 1,362 training and 341 validation identities, seed829711. The same readouts are then fitted on all 1,703 FIT identities for TUNE/HOLD reporting. These scores measure accessible information under one linear estimator, not full heterogeneous-model performance. Feature dimensions and spectra differ across representations despite the common fitting procedure. Prediction quality therefore need not track raw energy retention.

We report mean per-perturbation gene Pearson correlation and mean per-perturbation RMSE. Prespecified representation/depth contrasts receive paired 2,000-resample identity-bootstrap intervals on internal FIT validation. These intervals are conditional on the one split and estimator; they omit seed and grouping uncertainty.

## Saved full-predictor interventions

For the one-pass and earlier trained checkpoints, freeze the backbone, AG context, program maps, calibration and expression decoder. Collect pooled features at all six depths in one rollout and reuse cached backbone coefficients. The one-pass model retains its disabled old terminal route. The earlier trained model retains that route at its original depth twelve; only its added program route changes depth. Verify depth-twelve scores against the saved receipts before interpreting interventions.

State-observer tests check values, gradients and intermediate-depth equality. GPU pooling parity uses a declared float tolerance and records its maximum discrepancy. Numerical work stays on CUDA, with vectorized edge operations. Two Actions invocations have independent ninety-second caps. No neural training, loss modification, edge selection or sparsity penalty is performed.
