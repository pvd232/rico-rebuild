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

## Frozen CPU audit: exact verified observations (partial full-objective scope)

Six earlier selected control checkpoint identities resolved through native
producer artifact verification and were checked in through the diagnostic
stage using exact bytes on the authorized CPU. The three other original
control run inventories were not completely discoverable. The initial
upstream closure enrollment rejected a missing local payload; subsequent
diagnostics explicitly bind byte-identical verified local inputs and record
the historical native pointers and digests. No missing scientific records
or registry entries were fabricated.

In six deterministic sampled 128-query batches, the ratio of weighted to
baseline learned-identity gradient contribution norms was 1.213348 for
published queries (range 1.188701–1.225064), .844991 for additional queries
(.643149–.941943), and 1.079770 for the total proxy gradient
(.954592–1.151170). Mean baseline/weighted vector cosine .963025
(.873966–.993281). Cohort contribution vectors are computed with the same
whole-batch denominator, and cohort-mean norms are also retained. These
are six frozen proxy comparisons, not an accuracy estimate. Direct and
remaining objective gradients are not measured by this proxy-only scope.

Native verified run IDs and exact gradient report SHA-256:
- fold0 123464: 01MAND747H2PESXPVB5XEDVTWT / ba02d93281b65172a398cdbe15257486240cdf28649d41f2067b14d0d1b87e1e
- fold1 123464: 01MANDA7FQBB8G30W2BEKW8TJX / 7d952a437872d040f21b8876bd242b061733245dfeca2ac4bcc349dd2df19f31
- fold1 123465: 01MANDCGCPYGQCF92D2MJ07SPY / 66b80bb9a9a627cdc9976592277020e8a2dbe32edf436ab66194e41c72227e53
- fold2 123464: 01MANDBFW4VRV5J576J8ARR296 / 89b3cda509160339254815b899987bf0dcd610f69288dcee867aee5dc3431c23
- fold2 123465: 01MANDDJRAB9TWVYJKTR2QXGDS / c624544572cc146d7bc2f61e4852c9f17ac730d105b400a3b4d308861112be3c
- fold2 123466: 01MANDEPAX0DY4E6SHNDY0DWKF / f858350ba0e2728468cbc52ac375292051ee66106b81bf229effa401ada8155b

Default reduction value and gradients are bit-identical to the prior
implementation on the focused fixture. Control config serialization is
unchanged. Current source compared with the old control training source
563710fd0855626b408c3b97f49a1d3b777f407c differs in model training only
by the opt-in weight and extraction of the same unweighted proxy reduction.
The treatment runner records per-pair basis, initial teacher, initial
predictor, FIT scope, overlapping random streams, scorer axes and selection
checks; a failed check requires a newly matched control, not comparison by
assumption. No original TUNE/HOLD outcomes were accessed.
