# Bounded selective routing of process activity

## Question and experimental scope

The existing shared process programs provide useful perturbation-response
information. Earlier diagnostics show that the inherited recurrence settles
quickly and adds weak downstream activity. This experiment asks whether a
seed-conditioned selection of supported optional messages improves prediction,
and whether sparse selection helps relative to dense selection.

All arms continue the verified `program_real.pt` parent for six matched updates.
The parent already contains FIT-supervised program initialization and trained
predictor weights. The teacher, descriptors, donor responses, response basis,
control prediction and graph grouping are reused with their recorded lineage.
The experiment introduces a trainable router. It retains trainable AG context,
the original terminal route, the full objective and teacher alignment weight 1.
HOLD is development evidence. The [protocol](PROTOCOL.md) fixes the comparison
before new TUNE/HOLD measurements.

## Notation and inherited predictor

| Symbol | Meaning |
|---|---|
| q | Perturbation identity; 1,703 FIT, 82 TUNE, 272 HOLD identities |
| u, v | Source and destination activity-state indices, among 38,178 states |
| e | Directed edge with source u_e, destination v_e and relation r_e |
| r | Relation type |
| c | Routing pool: one destination/relation pair; v(c) is its destination |
| k | Recurrent update index; numerical iteration has no calibrated biological time |
| g | Pooled process group, among 2,981 groups |
| j | Output gene, among 5,000 genes |
| s_qv, h_qv^(k) | Membership disruption seed and activity after k updates |
| w_e, gamma_r, g_e | Raw edge weight, bounded relation coefficient and unknown-source gain |
| p_qe, p_qc0 | Non-null edge probability and null probability in pool c |
| lambda, B_c | Fixed FIT-calibration scalar and transmission budget of pool c |
| F_v | Fixed structural feature vector for state v |
| theta | Jointly trained predictor parameters, including router and readout parameters |

The program seed uses the inherited seven membership roles and their learned
effects. Original terminal execution uses its separate seed, including direct
gene disruption, and retains depth twelve in every arm. The router changes only
the additional process-program route.

For process-state set G_g, its group value and normalized representation are

\[
 z_{qg}=|G_g|^{-1}\sum_{v\in G_g}h_{qv},\qquad
 x_q=z_q/\max(\|z_q\|_2,10^{-8}).
\]

With learned U of shape 2981 by 128 and V of shape 5000 by 128,

\[
 f_q^{raw}=(x_q U)V^\top,\qquad
 f_q=f_q^{raw}/\max\{\operatorname{RMS}_j(f_q^{raw}),\sigma_F\}.
\]

Here sigma_F is the parent's fixed FIT-derived field scale. Both matrices keep
spectral norm at most 1.5. The existing shared nonlinear decoder combines donor
response coefficients, original terminal channels and f_q. Its bounded program
input has a maximum per-query prediction RMS influence of 25% of its fixed FIT
reference scale, including interactions. Prediction also retains the inherited
control shift. The same deployed prediction enters the gene-correlation loss.

## Supported optional messages

The whitelist in `selective_process_routing.py` contains optional OmniPath
signaling, product-to-regulator effects, GO-CAM regulatory effects, uncertain
activity translation and candidate stress engagement. Each pool has a single
destination and relation, preserving relation signs and roles during selection.
Product-to-input and catalyst dependencies, GO-CAM enabled-by links, required
complex components and curated stress-chain operators retain their inherited
semantics. All supported optional edges remain candidates, including edges whose
sources have zero activity at initialization.

F_v contains incoming and outgoing counts for every relation, absolute FIT
membership mass for each of seven roles, and five state-kind indicators.
Count/mass features use log1p followed by division by max(1, column maximum).
Kinds distinguish gene/other, named process, GO-CAM activity, complex and stress
states. These features use graph structure and FIT membership support.

Let t_e = log(1+|w_e|)/max(1, max_{a:r_a=r_e} log(1+|w_a|)) be the evidence
covariate. Edge index a in this maximum ranges over eligible edges of relation
r_e. t_e is a bounded weight feature; heterogeneous source weights have no
established common probability calibration.

The scorer uses two shared linear maps W_Q and W_K, with output width d=16:

\[
 \bar F_q=\frac{\sum_v s_{qv}F_v}{\max(1,\sum_v|s_{qv}|)},\quad
 Q_q=\tanh(W_Q\bar F_q),\quad
 K_e=\tanh(W_K[F_{u_e};F_{v_e};\mathrm{onehot}(r_e);t_e]),
\]
\[
 \ell_{qe}=d^{-1/2}Q_q^\top K_e+\beta_{r_e}
             +\eta t_e+\xi\tanh(|s_{q,u_e}|).
\]

Semicolons concatenate feature vectors. beta_r is a relation bias; eta and xi
are shared trainable scalars initialized to .25 and 1. Each pool also receives
a learned null logit nu_r, initialized to zero, as are beta_r. A private seed
819271 initializes identical W_Q/W_K in every routed arm. There are no free
perturbation-ID or query-edge parameters. AG remains active through its existing
region/occupancy/cis context modulation; the scorer introduces no new dynamic AG
input.

Dense routing applies softmax to the logits of a pool and its null. Sparse
routing applies 1.5-entmax. For an option i in a pool, including null,

\[
 p_i=[\ell_i/2-\tau]_+^2,\qquad \sum_i p_i=1.
\]

The threshold tau is solved by packed segmented bisection. A maximum subtraction
keeps the threshold bracket within [-1,0]. Twenty-six float32 iterations run
outside autograd. For upstream derivatives d_i = partial L / partial p_i,

\[
 \frac{\partial L}{\partial\ell_i}
 =\sqrt{p_i}\left(d_i-
   \frac{\sum_a\sqrt{p_a}d_a}{\sum_a\sqrt{p_a}}\right).
\]

Here a ranges over all options in the same pool. This analytic backward retains
the probabilities and segment indices, without retaining the solver's iteration
history. Values and gradients are checked against a dense sorting solution and
finite differences. The formulation follows
[Peters, Niculae and Martins, ACL 2019](https://aclanthology.org/P19-1146/) and the
[authors' implementation](https://github.com/deep-spin/entmax/blob/master/entmax/activations.py).

## Magnitude, null semantics and stability

An inherited ordinary coefficient is

\[
 D_v=1+\sum_{e:v_e=v}|w_e|,\qquad a_e=w_e\gamma_{r_e}g_e/D_{v_e}.
\]

The known relation coefficient preserves sign with magnitude <=.5. Unknown
relation and source gains learn either sign, with |g_e|<=1; g_e=1 for known
relations. Let E_v^keep denote retained ordinary edges into v and
A_v=sum_{e in E_v^keep}|a_e|. The inherited normalization guarantees A_v<=.5.
For a routed edge use

\[
 b_e=\frac{w_e}{1+|w_e|}\,2\gamma_{r_e}g_e,\quad |b_e|\le1,\qquad
 B_c=\lambda\frac{.5-A_{v(c)}}{n_{v(c)}},
\]

where n_v is the number of routing pools at v and lambda is fixed in [0,1].
The message from pool c is

\[
 M_{qc}=B_c\sum_{e\in c}p_{qe}b_eh_{q,u_e}.
\]

Since sum_{e in c}p_qe=1-p_qc0,

\[
 |M_{qc}|\le B_c(1-p_{qc0})\|h_q\|_\infty.
\]

Null mass genuinely reduces transmitted magnitude. Weak coefficient magnitudes
remain weak even in a pool containing one surviving edge.

For required predecessors R_v, define C_v(h)=min({0} union {h_u:u in R_v}).
Let m_qv be the inherited stress feasibility mask and rho=.8 sigmoid(theta_rho).
The program dynamics are

\[
 h_q^{(0)}=\tanh(s_q),\qquad
 h_{qv}^{(k+1)}=m_{qv}\tanh\left[s_{qv}+\rho\left(
 \sum_{e\in E_v^{keep}}a_eh_{q,u_e}^{(k)}+
 \sum_{c:v(c)=v}M_{qc}^{(k)}+\tfrac12 C_v(h_q^{(k)})\right)\right].
\]

Probabilities are computed once per forward pass from s_q and held fixed during
the recurrence. Tanh, the minimum, and the binary mask are 1-Lipschitz. Therefore
the fixed-seed state map has infinity-norm contraction bound

\[
 L_q\le\rho\max_v\left[A_v+\sum_{c:v(c)=v}B_c(1-p_{qc0})
              +\tfrac12\mathbf1_{R_v\ne\varnothing}\right]<.8.
\]

The budget is shared across all pools and retained ordinary transmissions at a
destination. The implementation records actual bounds and verifies the global
bound after optimizer updates. This is a state-convergence guarantee for fixed
seed and weights; it places no direct bound on expression error.

## Calibration, control and joint optimization

On the fixed 128-identity FIT monitor, compute initial first-step optional-message
RMS with lambda=1 in all three routed arms. The common target is the smallest
positive RMS. Each arm fixes lambda to target / its measured RMS. This exactly
matches that first-step scalar within floating-point tolerance. Later-state
message RMS, prediction influence, coverage and sparsity are measured separately.

The randomized control uses seed 730019 to derange non-null probability
assignments within destination/relation/source-kind strata. Null probabilities
and the probability multiset are preserved. Singleton strata retain their
assignments and are counted. All candidate edges, coefficients and original
shared-program memberships remain. The scorer trains jointly under this
permutation. Different activities and edge coefficients can yield different
coverage and later message geometry.

Five arms use direct programs, legacy recurrence, dense routing, sparse routing
and randomized sparse routing. Six matched 128-identity batches use order seed
123507, hiding seed 130918 and CUDA seed 343451. Parent Adam moments are restored
in their original groups before adding router parameters. Existing parameters
continue at .0003 times their inherited multiplier; U/V and new router parameters
use .001. Gain Adam receives one example-weighted mean-gradient update at .015
after six batches. Gradient norm cap is 5. The full inherited objective remains
active, including teacher alignment 1 and full-FIT reconstruction at each step.

FIT-only depth checks compare 2/4/8/12 against twelve using identical full-objective
training randomness. The common minimum acceptable depth requires state relative
error <=1e-4, prediction RMS error in FIT-reference units <=1e-5, and both whole
and router gradient relative errors <=1e-3. Scores never choose the depth.

## Runtime and interpretation

Numerical training inputs, fixed features, graph indices and active parameters
remain on CUDA after loading. Packed arrays implement batched gather/scatter
without a query-by-state-by-state adjacency or a loop over individual edges.
The recurrence and threshold solver retain their necessary sequential loops.
The existing resident episode compiler, evidence reuse, activation checkpointing
and contracted shared decoder are reused. Entmax zeros alone do not reduce the
packed kernel workload.

Each diagnostic/training invocation is capped at 90 seconds and saves its own
completed outputs. CUDA events measure actual full-objective forward/backward
cost, with the additional first-step attribution backward identified separately.
Independent reconstruction verifies the saved predictors and per-identity scores.
The paired identity bootstrap uses 2,000 draws with seed 889101, conditional on
this parent and training seed. These intervals do not estimate training-seed
variation. Learned gate assignments support predictive attribution; biological
causal identification requires additional evidence.

## Saved-checkpoint support audit

After the fixed comparison, a separate zero-training audit loads the graph and
saved activity/program parameters. It counts exact entmax zeros over every FIT,
TUNE and HOLD identity. To test access to the program readout, let R^(0) be its
set of pooled process states. Repeated reverse expansion gives

\[
 R^{(l+1)}=R^{(l)}\cup\{u_e:v_e\in R^{(l)}\}.
\]

Here l counts reverse graph steps, and the edge set includes ordinary and
required-component dependencies. A routed edge can potentially affect a
depth-k readout only if its destination lies in R^(k-1). This is a structural
upper bound, independent of actual activity, sign, feasibility or saturation.
The audit also counts permutable edges inside that relevant subset. It reads
no response arrays, changes no weights and performs no accuracy selection.
