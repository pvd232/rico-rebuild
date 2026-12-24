# How much neighborhood gradient can the shared encoder retain?

**At the 14 saved epoch-5 states, the original veto kept a mean auxiliary-to-response norm ratio of 1.15087%. The largest admissible continuous coefficients give 11.34947%.** The simpler budget-based binary rule gives 11.34945%. Nearly all the difference comes from ending the batch-wide veto.

This is a paired calculation at the [recorded C states](../evidence/C-steps.jsonl), seed 123464. Each policy sees exactly the same pre-update gradients. A new training trajectory would visit different states. The [pilot](../PILOT.md) stopped after epoch 5. No result here ranks models or predicts TUNE or HOLD.

## What the proof optimizes

For each of the 12 disjoint monitored parameter blocks, let $r$ be the weighted gene-correlation and coefficient reference gradient, $g$ the post-graph neighborhood gradient, and $c$ the recorded pre-veto coefficient after the original cap and ramp. The raw contribution is $t g$. Keep the base gradient intact, hold $c$ fixed and forbid transfer between blocks. Use the following first-order budget.

$$
0 \le t \le c, \qquad \langle r,r+t g\rangle \ge \tfrac78\|r\|^2.
$$

I chose the floor to preserve the protection implied by the original cap and cosine cutoff. At the 25% cap, cosine −0.5 costs at most 12.5% of the reference gradient's squared norm. A smaller offer can satisfy the same bound at a more negative cosine. This choice gives no evidence that 7/8 is the best empirical threshold.

Expanding the inner product leaves $t\langle r,g\rangle\ge-\|r\|^2/8$. For $d=\langle r,g\rangle$, the largest feasible coefficient is

$$
t^*=\begin{cases}
c & d\ge0,\\
\min\{c,\|r\|^2/(-8d)\} & d<0.
\end{cases}
$$

The binary optimum retains $c$ exactly when $cd\ge-\|r\|^2/8$ and otherwise uses zero. Both formulations avoid dividing by zero. If $c\|g\|\le\|r\|/4$, Cauchy–Schwarz makes $c/2$ feasible even in exact opposition. Thus a continuous rule always retains at least half the offer under the cap.

[GradientMass.lean](theory/GradientMass.lean) proves feasibility, maximality, cap preservation, the half-offer bound, sufficiency of the old local cutoff, and optimality for the sum of $t_b\|g_b\|^2$ over a finite family of blocks. This sum measures the auxiliary objective's first-order improvement from its own contribution. The norm ratios below are separate diagnostics.

For the actual base gradient $B$ with other losses, the guaranteed inequality is $\langle r,B+t g\rangle\ge\langle r,B\rangle-\|r\|^2/8$. The 7/8 fraction applies directly when $B=r$. The proof concerns one auxiliary before clipping, weight decay and AdamW. Two auxiliaries would have to share a budget.

## Certified replay

Each entry is the mean across batches of the ratio of the concatenated auxiliary norm to the concatenated reference norm on the monitored blocks. Percentages are rounded to five decimal places. [Exact lower and upper bounds](report.json) are separated by 0.0000001 percentage points. Each lower endpoint is inclusive and each upper endpoint is exclusive.

| Policy | Epoch 5, steps 57–70 | All offered steps 45–70 |
| --- | ---: | ---: |
| Original global cosine veto | 1.15087% | 1.06523% |
| Local cosine veto | 11.34075% | 7.83701% |
| Optimal binary under the floor | 11.34945% | 7.84329% |
| Optimal continuous under the floor | 11.34947% | 7.84330% |

In epoch 5 the original rule vetoed 12 of 14 batches. The local cosine test flags 19 of 168 blocks. Only four need attenuation under the budget. The continuous policy keeps the entire offer in 10 batches and both graph layers in every batch. Over all 26 steps, 5 of 312 blocks need attenuation. All five are listed here.

| Step | Block | Fraction of offered coefficient kept |
| ---: | --- | ---: |
| 54 | Occupancy | 72.464% |
| 57 | Region | 77.534% |
| 61 | Occupancy | 62.514% |
| 67 | Cis | 82.603% |
| 70 | Occupancy | 57.841% |

## Evidence and limits

1. [The adapter](verified/replay.py) pins the source SHA-256, step order, 12 named blocks, 1,703 roots and zero hidden retrieval. It parses the logged decimals as rationals, checks the original veto and weights, and checks the ramped offer within relative tolerance $10^{-14}$. The proof uses the recorded offer. Raw tensors and the logging process remain trusted inputs.
2. [The integer checker](lean/Certificate.lean) verifies the cap, full-or-tight optimality condition, retained fraction, veto and squared bounds for each ratio. [The generated instances](lean/Instances.lean) contain 26 batch checks and two total equalities by kernel reduction. Decimal quantities use scale $10^{24}$. The floor of each ratio times $10^9$ follows from two integer inequalities. The Python translation from JSON to Lean and the correspondence between the integer and real formulations remain outside the formal proof.
3. [The VIPER stage](verified/check.py) checks its source archive twice, regenerates the instances byte for byte, runs both Lean projects and checks the axiom output. It evaluates [one VIPER metric](verified/measure.py) 24 times. [Mass.ratio](lean/Mass.lean) specifies exact rational division and returns none for a zero denominator. Each window has eight endpoints and four rates. The metric certifies the division. The separate Lean checks establish the inputs to that division for these batches.
4. [The receipt](receipt.json), [measurement stream](measurements.jsonl) and [report](report.json) bind the recorded results to their run. The script below checks the exports against each other. A full VIPER replay also verifies the run and regenerates the proofs. The receipt and source revision must come from a trusted copy.

## Verification record

VIPER verified run `01MADXDVW88Z4JR8ZABGBP9MZD` locally. Cloud publication returned the same resolved-run digest. The receipt records the immutable storage revision. A fresh project built from Git commit `25bdc48a` with cached mathlib dependencies produced verified run `01MADY43K40502V4Q9AB4CPD3S`. The two runs matched on the input archive, Lean outputs, block decisions, batch floors, totals and all 24 exact values. A redundant cloud rerun was stopped during compilation. It contributes no evidence.

An independent 90-digit bisection calculation agreed with the 312 retained coefficients within absolute tolerance $10^{-65}$ and reproduced all 104 ratio floors. The export checker rejected seven negative controls covering status, definition, exact value, digest, position, run ID and missing data.

## Reproduce

Run the export check with Python 3.12 or newer. For a new local VIPER run, start from the repository root with its locked environment installed, Git configured and both pinned Lean toolchains available through elan. The separate project directory keeps the metric's import root and relative input paths stable. The commands use the repository's local storage setting. Fetching the mathlib cache requires network access.

```bash
set -eu
root=$(git rev-parse --show-toplevel)
d="$root/experiments/mil_residual_20261221/neighborhood_v2"
"$root/.venv/bin/python" "$d/optimal_mass/verify_evidence.py"
p=$(mktemp -d)
cp -R "$d/optimal_mass/verified" "$d/optimal_mass/theory" "$d/optimal_mass/lean" "$p/"
cp "$d/optimal_mass/do.sh" "$d/evidence/C-steps.jsonl" "$root"/{pyproject.toml,uv.lock,viper.toml,.python-version} "$p/"
cd "$p"
ln -s "$root/.venv" .venv
printf '%s\n' '.venv' '.lake/' '.viper/' 'experiments/' 'inputs/' '__pycache__/' > .gitignore
git init -q
git remote add origin https://github.com/pvd232/rico-rebuild.git
git add .
git commit -qm 'Replay the gradient budget'
(cd theory && lake exe cache get)
bash do.sh
```

Use VIPER commit `42a552133f6925797b0cd275e8b7ed798ae0ff71`. The real-vector proof uses Lean and mathlib 4.28.0. The data checks and VIPER specification use Lean 4.37.0. A fresh run has a new ID. Compare the archive hash, totals and exact values across runs.

## Conditions for a training claim

Keep the graph, initialization, objective, ramp, cap, learning rates, data order and paired seed fixed. The proposed intervention changes only the auxiliary coefficient per block. Before enabling it in training, check the emitted gradient against the base-only gradient plus the admitted auxiliary on every block, including zero and nonfinite cases. Log clipping and actual optimizer deltas separately. Treat missing evidence, cap failures and nonfinite values as failed checks. Preserve the predeclared stopping rule and count partial reductions separately from full vetoes.

Require independent VIPER evidence for the training lineage, checkpoint selection, split identities, preprocessing and prediction artifacts. The adjusted Pearson metric needs its own Lean specification, including centering, zero variance and aggregation. Keep model scores out of the certified gradient report until those checks exist. This audit leaves the training code unchanged.
