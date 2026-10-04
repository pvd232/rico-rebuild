# Connected routing readout: methods

## Question and scope

The v1 screen left two prerequisites unresolved. Only 2,087 of 81,808 optional edges could reach its pooled process readout, and FIT entmax assigned positive probability to every edge. The present experiment tests whether an explicit readout connection and FIT support calibration produce a bounded, trainable, genuinely sparse optional-transmission path. It does not compare held-out predictive accuracy.

We reuse the program checkpoint from run 36780362934, authenticated by SHA256 `e459d8550b5bdd8cc486e0a07d3b236e56c74264a66820fce3847626be7c2b00`. The parent's original terminal route, pooled shared process programs, donor retrieval backbone, and AG context remain active. The new parameters join the existing nonlinear expression decoder. All intended modules optimize the inherited joint objective; teacher alignment remains 1. No new external response dataset, gene-name join, or target-error fit is introduced.

## Notation and retained graph dynamics

There are N=38,178 activity states, E=81,808 eligible optional edges, 14,008 destination/relation pools, 1,703 FIT identities and G=5,000 gene outputs. Let q denote a perturbation, e a directed edge from u(e) to v(e), r(e) its relation, and p(e) its destination/relation pool. The same membership-only disruption seed s_q drives both routed rollouts; the separate original terminal route retains its existing direct gene knockdown seed.

Required-complex components remain a separate impairment operator C_v(h)=min({0} union {h_u: u is required by v}). The stress feasibility mask m_qv is unchanged. For fixed query gates, the routed recurrence is

\[
h^{k+1}_{qv}=m_{qv}\tanh\left[s_{qv}+\rho\left(\sum_{e\in K:v(e)=v}a_e h^k_{q,u(e)}+\sum_{e\in O:v(e)=v}B_{p(e)}\pi_{qe}b_e h^k_{q,u(e)}+\tfrac12C_v(h^k_q)\right)\right].
\]

Here h^(0)=tanh(s), K and O are retained and optional ordinary edges, and rho=.8 sigmoid(theta). Retained coefficients a_e use the parent's normalized evidence, learned relation coefficients, and unknown-source gains. Optional coefficients b_e use raw evidence w_e/(1+|w_e|), twice the bounded relation coefficient, and the same unknown-source gain; hence |b_e|<=1. Known directions/signs are preserved. The budget B_p divides the remaining .5 incoming budget among the destination's optional relation pools. Calibration is 1 in v2. Required components retain their separate .5 allowance.

The scorer uses the existing response-free topology, FIT-membership and state-kind features, signed seed summary, evidence covariate, and source seed magnitude. It contains shared query/key maps rather than query-ID parameters. Gates are computed once per batch and reused over recurrence steps. Candidate edges are retained even when their source is initially inactive.

## FIT-calibrated sparse support

Let ell_qe be the existing shared scorer output. On the fixed 128 FIT calibration identities, define c_p as the mean over queries of the maximum edge score in pool p. This produces a frozen, response-free pool reference. The calibrated edge and null logits are

\[
z_{qe}=\beta(\ell_{qe}-c_{p(e)}),\qquad z_{q0p}=\eta_{r(p)}-.5.
\]

The trainable null bias eta starts at zero. The fixed offset keeps the null in competition near each pool's initial best edge. For each pool, 1.5-entmax solves the unit-simplex projection with probabilities [max(z_i/2-tau,0)]^2, including its null option. Its analytic Jacobian is used; bisection iterations do not create a saved autograd graph. Existing independent dense-reference value/gradient tests are retained.

The reference candidate mask uses nonzero source activity (absolute value >1e-8) after twelve dense steps at beta=1, restricted to pools containing more than one optional edge. Beta is doubled from 1 up to 4096 and then bisected ten times to reach <=50% positive gates in this mask. Selection consults support counts only. Pool references and beta are frozen before supervised readout initialization. The all-FIT audit reports exact zeros separately from probability <=1e-8. It also reports potential absolute message mass removed, so a high count of negligible edges can be identified.

The null is not an edge. There is no division by surviving optional probability or message mass. Raising null probability therefore reduces transmitted graph activity. In the all-null limit the optional message is exactly zero.

## Readout connection across all state types

Let h_q^R denote the routed state and h_q^{off} the state produced by the same recurrence, parameters, seed, mask and depth with all optional coefficients zero. Define

\[
\Delta_q=h_q^R-h_q^{off},\quad x_q=\Delta_q/S,\quad f_q=(x_qW)V^\top.
\]

W is N by 128 and is shared across perturbations; V is the parent's existing 5,000 by 128 gene-program matrix. The new readout therefore includes gene/product, process, GO-CAM, complex and stress states. It does not require a destination to return to the old process pool. This supplies a structural route to the common prediction decoder for every optional edge; the audit separately checks whether the initialized destination projection is actually nonzero.

S is the median nonzero FIT contrast row norm, frozen after initialization. There is no per-query normalization of Delta. With all optional transmissions disabled, both recurrences agree, Delta=0, and the added field is exactly zero. The contrast is an internal graph-state attribution. It never subtracts a baseline prediction from a response target.

W is initialized using direct FIT historical responses Y projected onto the existing V. For X containing all FIT x_q rows, the dual ridge solution is

\[
W_* = X^\top(XX^\top+.01nI)^{-1}(YV).
\]

This minimizes a regularized squared error for the latent target YV. V need not remain orthonormal after parent training, so this is not claimed to be the exact full-gene least-squares solution. Coordinates without FIT support use the mean supported W row within their response-free state kind; a kind without supported rows receives zero. These fallbacks are reported. W is scaled to spectral norm 1 initially; W, U and V have caps of 1.5 during integration.

Let F be the median nonzero FIT RMS of f_q. The added field entering the decoder is

\[
\widehat f_q=f_q/\max(F,\operatorname{RMS}(f_q)).
\]

F is frozen. Thus each field has RMS<=1, while weak or null transmissions are not divided by their own vanishing magnitude. A nonzero field can be amplified substantially by FIT calibration; its numerical size is not a calibrated biological effect size.

## Common decoder, bounds and optimization

One new input column is appended to the existing paired-SiLU expression decoder. Its initial direction follows the existing output direction and its gain initially equals zero. Every old parameter and optimizer moment is copied; moments for the appended column/gain are zero-padded. Zero-gain expansion reproduces the parent. The original terminal channels share their existing signed-gain budget, and the original process program retains its separate budget. The new field receives its own <=25% FIT-reference prediction-influence budget. The architectural maximum is consequently 75% across the three groups, rather than the previous 50%; all terms still enter the same nonlinear units.

The new cap is .25 R/(2.4 o a), where R is the fixed parent FIT-reference RMS, o the fixed output scale and a the fixed activity scale. The constrained output map and paired-SiLU derivative have conservative combined Lipschitz bound 2.4. The input direction has unit norm and its gain magnitude is <=1, yielding

\[
\operatorname{RMS}[D(c,A,\widehat f)-D(c,A,0)]\le .25R.
\]

Calibration bisects this gain toward 5% aggregate prediction RMS on the fixed FIT monitor, with the reused initializer accepting 4–6%; it does not optimize a correlation score. If the gain reaches its cap, the achieved value is reported. W uses supervised FIT initialization, and this extra capacity must be shared by future matched comparison arms.

Since the gates are fixed during a rollout, tanh, the feasibility mask and the component minimum are 1-Lipschitz in the infinity norm. A valid recurrence bound is

\[
L_q\le\rho\max_v\left[\sum_{e\in K:v(e)=v}|a_e|+\sum_{p:v(p)=v}B_p(1-\pi_{q0p})+\tfrac12\mathbf1\{v\text{ has required components}\}\right]<.8.
\]

This bound is checked after updates. It describes recurrent-state stability, not the derivative of the entire seed-conditional scorer.

## Measurements and decision gate

All 1,703 FIT identities receive support and influence audits before and after exactly three joint integration steps. Meaningful sparsity requires >=25% exact zeros among active-source edges in multi-edge pools. Effective contrast coverage must retain >=90% of the dense candidate coverage. Aggregate prediction influence must exceed 1% of R and each query remain below 25.01%. The all-null field must be zero. Readout access, simplex accuracy, finite values and contraction must pass.

Depth 2/4/8/12 is compared against depth 12 on a fixed 32 FIT subset, using contrast error <=1e-4, prediction RMS error <=1e-5 R, full-objective gradient error <=1e-3 and router-gradient error <=1e-3. The smallest passing depth is selected. Deployed gene-loss gradients must reach W, U/V, backbone, AG context and the router; router norm must exceed 1e-5 and null-bias norm 1e-8. Post-update depth sensitivity is independently rechecked.

The three full-objective Adam updates use batch 128, preserved parent history, fixed identity/hiding/RNG streams and the protocol learning rates. All intended components train jointly. Fixed-readout softmax and gate-permutation interventions are descriptive FIT checks: neither receives its own W fit, so they are not matched training comparisons. Both saved predictors are independently reconstructed and replayed per identity. A separate set-intersection audit verifies retention of the same dense-supported identities, rather than only a ratio of coverage counts. Follow-up fixed-monitor interventions remove individual relation transmissions or process/non-process coordinates from the new readout to distinguish structural access from actual prediction influence. These read-only attribution checks were added after observing the nearly equal sparse/softmax FIT scores; they make no changes to trained checkpoints or selection thresholds.

Numerical data, sparse indices, active parameters and buffers remain on CUDA within each stage. Packed gather/scatter avoids a query-by-state-by-state adjacency. The shared decoder uses contracted matrix products. Timings use CUDA events and synchronized stage durations; peak allocated memory is recorded. Every executable stage has a 90-second shell cap. The established L4 concurrency lock remains in place. No new TUNE/HOLD predictions or accuracy selection occur; existing upstream assets, split descriptors and control shifts are reused.
