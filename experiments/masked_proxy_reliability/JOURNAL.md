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

## Full CUDA gradient audit and matched FIT-only results

All three frozen CUDA audits verified; seed 123464, one per outer fold.
The direct-loss gradient is 2.24–5.70% of the remaining objective norm
on graph parameters and 2.34–5.50% on query parameters. The unweighted
masked-proxy contribution is 25.32–40.13% of the remaining objective
norm on learned identity, and exactly zero directly on query and graph
parameters. The arithmetic mean weighted/unweighted cohort gradient norm
ratios are 1.192227 (published) and 0.683341 (additional). These are gradient
norm ratios, not additive percentages of the total gradient.

Exact full gradient run IDs and report hashes:
- fold0: 01MANHZPJQD9QBCJBHV6RVP2AA / b43b9177715df28f38d24a9dc8bbbb9afa4ab85e675c33dc93247f6c14333115
- fold1: 01MANHZP9DNWH9D0MGTMVSQQ58 / fc9cc0214a2c152a6138fda31795836c206198bf9d8438a14ad9a961bca45568
- fold2: 01MANHZNQKYESRCYSVWEHBRC4R / 1f6215d0b028f67a394e8589f8807b491e21729a2566e40772a4532d1b7191b8

The first native full-audit attempt rejected frozen parameters; the corrected
audit includes only trainable tensors. The initial broad producer closure
was stopped before training; exact fold-only source checksums and roles
were retained. Two initial weighted fits failed final file-access validation
because the declared receipt was unused; the corrected training stage
validates that receipt against its exact manifest and training inputs.
The Europe Spot instance was preempted; its replacement in India completed
the third fold. All nine final weighted runs verified and passed exact
historical control matching. No treatment or stopping rule changed.

| Fold | Seed | Control outer-FIT | Weighted outer-FIT | Weighted run |
|---:|---:|---:|---:|---|
| 0 | 123464 | 0.371344630 | 0.371348615 | 01MANJH63W5JJHBF722S94Z0DT |
| 0 | 123465 | 0.368942997 | 0.369004055 | 01MANJXJ9T0BTDD4KWMY54A09H |
| 0 | 123466 | 0.370310888 | 0.370324747 | 01MANKC3DST79ZQZXYSRH6DAA1 |
| 1 | 123464 | 0.367787583 | 0.367802005 | 01MANJH8Z28XXG1D78SSG9AV5E |
| 1 | 123465 | 0.367727454 | 0.367731118 | 01MANJXF2FKJM3TRVQY9A70CFN |
| 1 | 123466 | 0.366966724 | 0.366971507 | 01MANK9304Y6D33B43JKP49435 |
| 2 | 123464 | 0.362880589 | 0.362917496 | 01MANK8T1R6W9E792EWQXTZQZH |
| 2 | 123465 | 0.363132033 | 0.363137837 | 01MANKSFREM9T5D25Z46ECY83S |
| 2 | 123466 | 0.363285903 | 0.363397029 | 01MANM7ASYJR3N2YN7Z2EF0576 |

Aggregate: 0.366933228 → 0.366961615; paired delta +0.000028388.
Paired 95% interval [+0.000001994, +0.000056282].
Seed mean deltas: +0.000018427, +0.000023519, +0.000043216.
Published cohort delta +0.000056798; additional cohort delta +0.000006918.
The prespecified statistical advancement rule passes. The magnitude is
negligible relative to the desired predictive gains; no production
accuracy claim or additional original TUNE/HOLD fit is made here.
Original TUNE/HOLD outcomes remain sealed.

Native aggregate: 01MANN4P6MVT95WN52ZP8JTJRZ, report SHA-256
`b9e15c93963307baa30b9cc8bad7df385a1c0b63621a1b9d2899165fefe58d55`.
The compact result receipts are in `evidence/`; full score packets and
training records are retained in the private VIPER recovery snapshot.
Source commit `c1fa7bcb8a14d65cdc0b52e9571e841f1b8bb880`.
