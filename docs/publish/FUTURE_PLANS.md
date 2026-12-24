# RICO future plans: learning distributions of cell responses

**Decision to make:** Can a student that sees only biological priors and the graph predict more about an unseen perturbation by learning from a teacher that models how individual cells respond?

Start with the cheapest representation that answers the question. A distribution-aware teacher can encode a set of cells into a fixed vector. A generative teacher adds a decoder that can draw new responses. Test the value of those two capabilities separately.

## Why test this now?

The [current MIL teacher](../../src/rico/domain/mil/teacher.py) attends to cells from one perturbation and pools them into a retrieval key. Two bags can have the same average even if every cell responds moderately in one bag and only half respond strongly in the other. A good prediction of the mean alone tells us little about whether the key preserves that distinction.

The first K562 screen compared real bags with copies of their mean. With a cap of 32 cells **per perturbed gene**, real bags gained 0.001514 mean HOLD Pearson across three seeds. The paired 95% interval was [0.000378, 0.002713]. This was the only tested depth with an interval above zero. Treat it as an exploratory finding selected across depths. The [study journal](../../experiments/rico_information/JOURNAL.md) defines the contrasts and the [input record](../../experiments/rico_information/external/README.md) describes the sampling limits.

Keep the acquisition question separate. In a 27,200-cell probe, the attention teacher with a ridge student scored best at 850 perturbations averaging 32 cells each. Ridge alone favored 425 averaging 64, while 32-neighbor retrieval scored similarly at 850 and 1,700. Repeat the grid with the full graph student before recommending a sequencing budget. Follow the journal's exact totals and report both capped and redistributed counts.

## First decision: what survives averaging?

Use the two independent 32-cell redraws (1224 and 1225), each with optimizer seeds 123464–123466. Keep the original discovery draw separate. Compare the same cells, response supervision, graph, masks, donor bank, control matching and training budget within each pair. Publish every arm, including negative results.

| Teacher input | What the comparison tells us |
|---|---|
| Repeated projected mean, with bag size preserved | How much a mean-only teacher recovers |
| Independent Gaussian draws rescaled to the observed mean and variance of each coordinate | Whether marginal second moments recover the advantage |
| Mean, diagonal variance and count fed to a parameter-matched encoder | Whether explicit summaries outperform synthetic bags |
| Independent shuffles within each coordinate | Whether dependence between coordinates matters when each marginal stays intact |
| Centered rotations that preserve the mean and sample covariance | Whether information beyond second moments helps |
| Original cells | Reference for every contrast |

If real cells beat the Gaussian control, test covariance and marginal shape before attributing the gain to distinct cell states. Repeat the comparison within capture lanes (GEM groups). Cross training bags with inference bags so the effect of teacher training can be distinguished from better donor keys at inference. See the [efficiency protocol](efficiency.md) for controls.

## Generative distillation

1. **Teacher, FIT only.** Encode a bag of measured cell responses into a perturbation-level representation. Give the decoder a separate source of cell-level variation. Train on one subset of a bag and score disjoint cells from the same perturbation. Compare against a non-generative set encoder with matched capacity.
2. **Student, unseen perturbations.** Predict the teacher representation from biological annotations and graph context. Distill the representation alongside the existing response loss. Exclude query outcomes from the student inputs, graph features and donor memory. Use self-exclusion for FIT queries.
3. **Two inference paths.** Keep a deterministic head for fast mean predictions. For distributional queries, condition the decoder on the **student-predicted** representation and draw cells. Compare these draws with draws conditioned on the measured teacher representation to quantify what distillation loses.

Start with a conditional variational autoencoder. Check that the decoder uses the perturbation representation and that samples preserve within-perturbation variation. Test a conditional normalizing flow if explicit density estimates would help, then conditional flow matching if simpler decoders miss reproducible mixtures. Track training cost, memory, mean-prediction latency and cost per sampled cell for each model.

## What would justify the extra complexity?

- **Mean prediction:** report paired per-perturbation Pearson across the fixed 5,000-gene panel. Average over seeds within perturbation and report seed dispersion, draw-specific effects and 20,000 paired bootstrap resamples. Use the journal's ±0.001 equivalence margin. An interval crossing zero alone leaves the question open.
- **Distribution prediction:** preselect a held-out sample metric such as energy distance. Also compare variance, covariance, transcriptional programs, responding-cell fractions and state frequencies against independent real cells. Define states and response thresholds on FIT or separate controls. Use split halves of real bags to estimate measurement noise. Keep perturbations as the units of replication and label synthetic cells as model outputs.
- **Generalization:** freeze settings on TUNE. Treat reused K562 HOLD as exploratory. Confirm on a reserved screen such as RPE1, Jurkat or HepG2, using the [control-matching protocol](README.md). Report whether gains persist after removing the largest per-gene improvements.

If summaries match the original bags, prefer the simpler teacher for mean prediction. Advance a generative model when its student improves a prespecified endpoint over the matched simpler alternative on held-out perturbations. A distribution-only improvement can justify the optional sampling path even when the deterministic head stays the same.

## VIPER evidence

Require VIPER for each new experiment. Record the code revision, parent artifacts, split and cell identifiers, draw and optimizer seeds, controls, hardware, transforms and checkpoints. Lock prediction hashes before scoring HOLD. Keep publication asynchronous and verify durable copies before releasing workers. Identify external training explicitly when VIPER verifies a later capture or scoring stage.

| Evidence | VIPER run |
|---|---|
| Initial 54-fit paired scoring | `01MAH8FGPHV32Z9K0TZ26QBM8X` |
| Equal-budget diagnostic scoring | `01MAH98S4RX8NRS0W9XY5R66XA` |
| Transport gain attribution | `01MAH908KXTHXWFG0BJ47W7NQZ` |
| Independent redraw dispatches | `01MAH8V6WDY1QQH4END354ACQN`, `01MAH8V6WDQNXWB2TZPRKK2DA1`, `01MAH8X1E5RT77E1TV7J6B8X3P` |
