# Fresh 16-epoch unified comparison

The fresh predictor trains stably and exceeds the historical seed-123460 HOLD reference. It does **not** demonstrate a useful contribution from the directed biological activity input. Real targets do not meaningfully outperform the matched shuffle, and the real model trails the freshly trained heterogeneous baseline on HOLD. This is a completed negative result for the intended mechanistic improvement, not a successful biological model.

[Training Actions run](https://github.com/pvd232/rico-rebuild/actions/runs/36764918167) · [6-second endpoint audit](https://github.com/pvd232/rico-rebuild/actions/runs/36767169024) · [Protocol](../FRESH_UNIFIED_TRAINING.md) · [Checkpoint and artifact receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/fresh_unified_v1/github_receipt.json)

## Fixed endpoint

| Model / intervention | TUNE | HOLD |
|---|---:|---:|
| Fresh heterogeneous baseline | 0.661991354 | 0.619210641 |
| Fresh unified, real evidence | 0.662274936 | 0.619135903 |
| Fresh unified, shuffled activity targets | 0.662271034 | 0.619127199 |
| Real checkpoint, activity disabled | 0.662280218 | 0.619137294 |
| Real checkpoint, AG context disabled | 0.662169974 | 0.619134407 |
| Historical heterogeneous reference | 0.662507765 | 0.618852720 |

The real-minus-shuffled HOLD difference is 0.000008704. Its paired perturbation-bootstrap 95% interval is [-0.000017752, 0.000038900]. This does not establish a positive effect. The real-minus-fresh-baseline HOLD difference is -0.000074738, with interval [-0.000255279, 0.000097293]. These are single-seed, identity-resampling intervals, not independent seed or biological replication.

All three trained arms receive 16 complete FIT epochs and 224 minibatch updates. Checkpoint interventions are evaluation-only changes to the saved real model, not separately trained controls. The historical reference has a different training readout and is not the matched architecture comparator.

## Learning and optimization

![Full learning curves](../../../../../archive/reports/direct_mil_gap/regulatory_priors/fresh_unified_v1/learning_curves.svg)

Learning is initially rapid: HOLD rises from about 0.521 before training to 0.584 after epoch 1 and around 0.619 by epoch 10. FIT losses continue falling in the later stage while HOLD mostly plateaus and fluctuates. The fixed epoch-16 result is reported; no best-HOLD checkpoint was selected.

The real mechanism's FIT prediction effect rises from 0.034% of the fixed response reference at initialization to a peak of 0.705%, then falls to 0.463% at epoch 16. Its removal slightly improves TUNE and HOLD. The global signed-gain budget reaches its bound, but this does not make every route strong: channel sparsity, cancellations, propagation attenuation and shared decoding still govern the actual effect. Raising that budget is not established as a solution.

All 12 integration/parity tests pass. The largest training gradient norm is 0.5532, with zero clipped steps or nonfinite stops. The intended AG, activity and decoder parameter groups receive gradients. Saved parameter differences confirm that activity seeds, propagation, source strengths and terminal gains changed. Both decoder spectral bounds remain at or below 1.5 within numerical tolerance; the fixed linear response-factor gains remain within 1.3e-7 of one. Final checkpoint reloads reproduce all scores.

Training remains GPU resident with vectorized activity-edge operations; host transfers are used for logging, receipts and checkpointing. Peak allocated memory is 11.86 GiB. The three arms spend 36.10 minutes inside their training loops; the complete staged Actions run takes 50 minutes 52 seconds including initialization, evaluation and checkpoint/job overhead. The endpoint audit takes 6.31 seconds.

## The coverage problem is numerical as well as structural

| Split | No candidate route / exact zero | Connected but below amplitude screen | Total |
|---|---:|---:|---:|
| FIT | 664 | 140 | 1703 |
| TUNE | 20 | 6 | 82 |
| HOLD | 80 | 25 | 272 |

The amplitude screen is descriptive: a connected query's bounded activity RMS is below 1% of the median connected FIT query (FIT median 0.413640). This measures the activity input, not prediction influence or successful biological information. The disconnected queries have exactly zero activity output. Clearing the screen does not prove usefulness.

At least 105 of 272 HOLD queries therefore have no route or a very weak activity input under this screen. Training does not repair this pattern: the weak connected HOLD count is 25 both initially and finally, and the missing-route count is fixed at 80.

Longer routes can be dramatically attenuated even after channel calibration. On HOLD, the median bounded activity RMS is 0.6012 for the 37 queries with shortest route depth 1, 0.0374 for the 13 at depth 3, and 8.27e-6 for the 10 at depth 4. The two depth-8 queries have median RMS 3.23e-12. These are heterogeneous groups and some long stress routes are stronger exceptions; the depth summaries are not a causal intervention on normalization. They establish that path existence is a poor substitute for numerical influence.

The runtime multiplies bounded typed couplings, a global propagation factor and incoming-degree normalization at each update. The learned global factor moves only from 0.4000 to 0.4144. This provides a concrete attenuation mechanism to test, but the audit does not show that amplifying weak patterns would improve prediction.

## Where the small baseline shortfall occurs

For the 192 connected HOLD perturbations, real-minus-fresh-baseline mean PD is +0.0000894. For the 80 disconnected perturbations it is -0.0004686. Weighted by group size, the disconnected group more than accounts for the overall -0.0000747 difference.

Those 80 inputs have exactly zero direct activity output. Their prediction differences therefore arise from the jointly learned backbone, AG context and/or shared decoder, rather than direct activity messages for those queries. This decomposition does not identify which of those components is responsible.

The apparent benefit for connected queries is also not evidence of useful target biology: within that group, real-minus-shuffled HOLD is only +0.0000038 with an interval spanning zero. AG context and decoder capacity are common to those two trained arms. Subgroup results are descriptive and do not define a selected model.

## What the next correction must address

The implementation still falls short of the agreed requirement to learn missing process-to-expression effects. Existing scalar gains can reweight candidate target routes, but cannot create a response program for a process with no terminal route. The direct target gains are also shared across sources within each terminal relation, limiting how differently distinct regulators or processes can affect the same gene.

The next architecture work should make FIT-supported, shared process response programs learnable within the jointly trained predictor, while retaining the directed prior routes and AG context. Parameter sharing should follow FIT support so indistinguishable activities do not acquire thousands of independent programs. A null for a learned program must disrupt biological sharing or assignments; merely permuting output columns can be absorbed by a free output map and is not a sufficient control.

Before another full accuracy run, a short FIT-only capacity and propagation check should establish that the intended process effects can be represented and receive useful gradients without vanishing over the relevant route lengths. The global change on queries with no activity route also needs to be separated from the direct biological-input effect. The current evidence does not justify another amplitude sweep or a claim that larger messages will generalize better. These corrections have **not** been implemented or validated by this run.

## What this run can establish

This run freshly trains the predictor from the declared FIT-derived inputs. The heterogeneous backbone, AG encoders and context route, directed activity parameters and shared decoder all start from one new zero-update initializer. Each arm then receives 224 minibatch updates over 16 complete passes through 1,703 FIT identities. The 13 activity gains receive 16 example-weighted full-FIT gradient updates. No historical predictor checkpoint or saved evaluation prediction initializes the model.

The existing FIT teacher keys, Family64 features, response basis, donor memory and cached control-state predictions (the calibrated shift added at evaluation) are reused with hashes. Their construction is part of the declared input lineage, but this run does not rebuild the upstream teacher or independently preserved control predictor. The raw run manifest's \`evaluation_predictions_reused: false\` refers to the response predictor's scores; as a blanket statement it is too broad because the control-state shifts are cached predictions. The receipt therefore records the two components separately. No claim of a complete pipeline rebuild is made. Fresh predictor training is complete only once the endpoint and strict replay assertions pass; full upstream rebuild acceptance remains separate.

The heterogeneous control uses the established eight relations and fixed basis-sum readout. Real and shuffled arms retain the reviewed AG TF–region–gene graph, process/reaction semantics, OmniPath signaling and complexes, GO-CAM, eCLIP, Reactome RNA products and curated stress routes. They share the bounded AG context route and common signed decoder. The shuffle permutes terminal activity targets, preserving per-query channel coverage and norms before learning, with identical normalization and gain bounds. Learned endpoint magnitudes may differ. It does not test the AG context route or preserve each output gene's incoming degree.

All arms use the same deployed-readout gene loss, coefficient loss, teacher alignment at weight one, reconstruction and metric terms. The historical 0.618852720 endpoint used a different training readout; the new baseline is the matched control for this comparison. This experiment does not isolate the effect of teacher alignment.

## What remains restricted

The directed activity graph has one scalar state per biological activity. It learns typed propagation, process-source scalar strengths and terminal per-gene gains. Existing target masks define where activity may reach expression. The current compiler and decoder do not add a learned process-specific expression program for processes with no candidate terminal route. This limitation is separate from whether an existing route has a useful sign or sufficient strength.

The shared nonlinear decoder can interact with backbone features, and multiple masked channels can carry different patterns. The entire model is therefore not a single rank-one map. Nevertheless, sharing one per-target gain within a terminal relation restricts source-specific translation, especially where different processes affect the same RNA in different ways.

Propagation also repeatedly multiplies bounded relation coefficients, a global propagation factor and incoming-degree normalization. A structural path can therefore have a very small numerical effect. The endpoint audit measures this possibility; topology alone cannot establish usable coverage. It also cannot establish that stronger propagation would improve accuracy.

No imported knockdown response profiles, PROGENy signatures or other new external response supervision are added. Complex Portal recovery, typed Metabo import and fuller K562 context filtering remain outstanding. These omissions must not be presented as completed biological coverage.

## Interpretation rules

The training endpoint was fixed at epoch 16 before outcomes. No TUNE/HOLD score selects a checkpoint or terminates this run. HOLD has already been repeatedly inspected and remains development evidence. Single-seed perturbation bootstrap intervals describe variation across this split's identities, not training-seed reproducibility or independent biological replication.

Checkpoint disabling measures the contribution of an input to that trained model. It is not an independently trained activity-free control. The fresh heterogeneous arm supplies an architecture baseline; real-versus-shuffled training tests the terminal biological assignment. A tiny real-over-shuffled difference, a recovered historical score, or nonzero gradients alone cannot establish meaningful mechanistic prediction.


## Reproducibility files

- [Raw full training record](../../../../../archive/reports/direct_mil_gap/regulatory_priors/fresh_unified_v1/fresh_training.json)
- [Raw endpoint audit, depth strata and paired intervals](../../../../../archive/reports/direct_mil_gap/regulatory_priors/fresh_unified_v1/endpoint_audit.json)
- [GitHub run, checkpoint, initialization and artifact hashes](../../../../../archive/reports/direct_mil_gap/regulatory_priors/fresh_unified_v1/github_receipt.json)
- Training code: [pinned runner](https://github.com/pvd232/rico-rebuild/blob/076b1a787855e45c82c6cb7dea982c9a412b6ca0/tools/train_fresh_unified.py)
- Activity parameterization: [pinned module](https://github.com/pvd232/rico-rebuild/blob/076b1a787855e45c82c6cb7dea982c9a412b6ca0/src/rico/domain/mechanism_activity.py)
- Graph compiler: [pinned compiler](https://github.com/pvd232/rico-rebuild/blob/076b1a787855e45c82c6cb7dea982c9a412b6ca0/tools/compile_mechanism_graph.py)

The Actions audit artifact additionally contains per-perturbation scores, identities, route depths and activity arrays, plus PNG/SVG plots. Training artifacts retain the new checkpoints at epochs 1, 4, 8, 12 and 16. The receipt records their expiry dates and the saved L4 paths; no permanent publication archive is claimed.
