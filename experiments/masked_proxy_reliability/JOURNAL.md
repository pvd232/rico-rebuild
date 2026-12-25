# FIT-only masked-proxy reliability intervention

## Predeclared objective and gradient audit

Let $F$ be a development FIT fold, containing $N$ perturbations, with
published-membership cohort $P$ and additional cohort $A$. All geometry,
teacher inputs, donor masks and reliability estimates are fitted within $F$.
Only the separate 82-query inner-FIT selection set chooses the checkpoint.
The 568/568/567 outer-FIT queries are scored after freezing the checkpoint;
original TUNE and HOLD outcomes remain sealed.

For query $i\in F$, the existing projected cell-response reliability is
$$
 r_i=\frac{(\|\bar z_i\|_2^2-\mathrm{tr}(\widehat{\mathrm{Cov}}(z_i))/n_i)_+}
 {\max(\|\bar z_i\|_2^2,10^{-12})},\qquad
 w_i=\frac{r_i}{\max(N^{-1}\sum_{j\in F}r_j,10^{-8})}.
$$
It already weights coefficient, gene-correlation and teacher-alignment
losses. A separate off-basis residual correction weight is unchanged.

The direct reconstruction loss remains
$$
 L_D=0.1\,N^{-1}\sum_{i\in F}d_i,\qquad
 d_i=d^{-1}\|q_i W-Y_i\|_2^2.
$$
The query $q_i$ is the full unmasked learned graph query, $W$ is its
trainable linear reconstruction head, and $Y_i$ is its fixed normalized FIT
response target. For a masked batch $B\subset F$, hide all $B$ and the
standard additional randomly chosen donors. Let $D_i$ contain the top 16
eligible FIT donor indices by cosine similarity $s_{ij}$, and let $v_j$
be the fixed FIT response graph seed vector.
$$
 p_i=\sum_{j\in D_i}
 \frac{\exp(s_{ij}/0.18)}{\sum_{k\in D_i}\exp(s_{ik}/0.18)}v_j,\qquad
 e_i=\frac{\|p_i-v_i\|_2^2/64}
 {\max((64N)^{-1}\sum_{j\in F}\|v_j\|_2^2,10^{-12})}.
$$
The sole treatment replaces $L_{M,0}=0.1|B|^{-1}\sum_{i\in B}e_i$
with $L_{M,1}=0.1|B|^{-1}\sum_{i\in B} w_i e_i$. Weight is per query,
not per selected donor; the denominator, temperature, multiplier and
donor availability remain identical. No new loss or gate is introduced.
The direct reconstruction, all existing weighted losses and the separate
residual correction are unchanged.

At each frozen control checkpoint, use a deterministic audit batch and mask
with exactly the same feature state for both reductions. Define
$g_{D,C}=\nabla_\theta[0.1N^{-1}\sum_{i\in C}d_i]$ and
$g_{M,C,t}=\nabla_\theta[0.1|B|^{-1}\sum_{i\in B\cap C}w_i^t e_i]$
for each cohort $C\in\{P,A\}$ and shared parameter group (	heta).
Report actual summed contributions (with the production whole-batch
denominator) and cohort-mean gradient norms (multiply by $N/|C|$ or
$|B|/|B\cap C|$), their vector sums, cross-cohort cosine, and cosine/norm
relative to the remaining weighted objective. Gradient directions, not
parameter drift, establish contribution. The masked proxy loss reaches the
learned identity projection directly, not the query/graph encoder parameters;
the direct reconstruction can reach both. Deterministic CPU audit draws,
if necessary, are paired within this audit but are not claimed identical to
historical CUDA RNG.

## Matched training

Same three original-FIT folds and seeds 123464, 123465, 123466; same verified
fold inputs, architecture (learned G, locked-zero process contribution),
teacher 25 initial epochs, max predictor passes 32, minimum 8, patience 5
and inner selection rule as region-alignment controls. Reuse historical
control scores only after exact default-loss/gradient, source/config,
initialization and overlapping RNG digest parity, else run matched controls.
Treatments are evaluated once on frozen outer-FIT checkpoints; bootstrap
paired perturbations averaged across seeds (20,000 draws, seed123465),
with published and additional cohorts descriptive. Advance only if every
seed's mean outer-FIT delta is positive and the paired 95% lower bound is
positive. Original TUNE/HOLD are not used for selection. No direct-only or
combined treatment is authorized. Report explicit limitations if matched
training cannot be provisioned.
