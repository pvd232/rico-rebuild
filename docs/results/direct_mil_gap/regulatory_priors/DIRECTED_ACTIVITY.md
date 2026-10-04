# Standalone process activity: AG regulatory graph omitted

**Scope correction:** this run instantiated the heterogeneous gene graph, not the AG region graph. It omitted AG region encoders, occupancy/cis relations and their evidence. It is a standalone process-input control and does not evaluate the requested AG-plus-process architecture. The omission was an implementation mistake, not a justified biological exclusion.

The model now executes directed updates between explicit activity states. GitHub Actions run [36704446025](https://github.com/pvd232/rico-rebuild/actions/runs/36704446025), [matched job](https://github.com/pvd232/rico-rebuild/actions/runs/36704446025/job/109851277481), completed successfully on `mantra-rico-l4` at code revision [`9153c197f823d47e13d9b887a878cc72bc43a358`](https://github.com/pvd232/rico-rebuild/commit/9153c197f823d47e13d9b887a878cc72bc43a358). The four-arm training process, including shared preparation, GPU checks, evaluations and checkpoint saves, took **60.301 seconds**, under its 90-second timeout. Each arm took 10.8–11.9 seconds after preparation. Ten semantic tests passed in Actions.

**The mechanism is operational. The first four-update predictive comparison is negative.** Real directed evidence underperforms both the continued heterogeneous baseline and the partially rewired control on TUNE and HOLD. This is a short optimization result, with no claim of convergence or a definitive rejection of activity modeling.

## What executes

The graph has 14,284 named activity states and 27,737 directed dependencies, derived from the pinned Reactome/CORUM/MitoCarta process archive. A reaction's net-produced physical entity is joined to the exact same entity when another reaction consumes it or uses it as a catalyst, activator or inhibitor. Physical-state identity retains the source's modified-state and compartment distinctions. Unchanged carried-through entities and small-molecule hubs are excluded as producers; ambiguous reversible links are excluded by the compiler. Complex composition and alternative-member exposure are evaluated before seeding process states.

Dependencies comprise 22,776 product-to-input candidates, 2,874 product-to-catalyst links, 1,433 product-to-activator links and 654 product-to-inhibitor links. Product-to-input coupling has a learned unrestricted sign. The three controller types retain their local activity sign while learning strength. These are supported candidate activity dependencies. Their existence does not establish a kinetic effect or expression-response sign in K562.

For intervention \(q\), compiled role exposures produce a learnable signed input \(u_q\). The model performs two updates:

\[
a_q^{(0)}=\tanh(u_q),\qquad
a_q^{(\ell+1)}=\tanh\!\left(u_q+\rho\sum_r c_r A_r a_q^{(\ell)}\right),\quad \ell=0,1.
\]

The sparse matrices use target-by-source orientation. Incoming mass summed across relation types is at most one. Relation coefficients have absolute value at most one, and \(\rho=0.8\,\sigma(\theta)\). Activity magnitudes are bounded by tanh; the shared update has an infinity-norm contraction bound below 0.8. The numerical test also exercises a feedback cycle. Two unrolled steps provide a bounded-depth response model; they do not simulate equilibrium kinetics or temporal expression dynamics.

There are 3,789 states with at least three FIT intervention ancestors within the chosen depth. Their readout parameters form 2,980 groups. Sharing uses exact FIT intervention-role signatures followed by two rounds of typed incoming-neighborhood refinement. With the shared coupling parameters used here, tied states have identical FIT computations through that depth. Named states remain separate while propagating; tied states are averaged for readout to avoid duplicate annotations multiplying their contribution. Unsupported states may transmit activity but receive no independent readout program.

The grouped states map directly into the existing student's **256-dimensional** hidden layer. The earlier additional 64-dimensional pooling layer is removed. This still entails a learned projection into the student's existing hidden space; preservation of every useful biological distinction is unproven. The new module has **762,893 parameters**, mostly the grouped-state readout. The current model learns seven input-role parameters, four relation-level couplings, propagation strength and output gain. Couplings are shared by relation type; individual edge kinetics or independently learned edge effects are outside this version.

All previously trainable backbone, student and retrieval-scorer parameters remain jointly optimized. Teacher alignment is inherited unchanged. The gene-Pearson term uses the actual deployed gain-2/shift-100/temperature-0.975 readout in every arm. Coefficient, alignment, reconstruction and metric terms remain inherited.

## Scale, residency and actual route verification

Calibration uses FIT only. Each arm's median nonzero initial FIT contribution is 2% of the original FIT hidden-state norm. A smooth radial bound preserves differences between small and large messages while capping the contribution at 10% of that fixed reference. Per-query messages are not forced to unit norm. Real and rewired arms share coverage, initial parameters, typical FIT scale and the hard upper bound; individual query amplitudes are allowed to differ. Initial FIT RMS fractions are 0.018496 and 0.018530 respectively.

All graph buffers, states, parameters and readout constants reside on CUDA. The implementation uses constant sparse matrices, vectorized state updates and a cached process computation shared by the minibatch and full-FIT reconstruction calls within each optimization pass. Cache invalidation follows parameter updates and mode changes. Peak allocated CUDA memory was **3,742,967,808 bytes**, approximately 3.49 GiB.

The synthetic check verified exact two-hop propagation, zero reverse flow, zero distal effect after one hop, inhibitory sign, gradients to the upstream intervention and coupling, and bounded feedback. The actual-data check used **PRMT5 (HGNC:10894)**:

- Source activity: `REACTOME:BiochemicalReaction10115`, “PRMT5:WDR77, PRMT7 methylate arginine-3 of histone H3.”
- Product/controller witness: `Protein25274`, through inhibitory `Control1899`.
- Destination activity: `REACTOME:BiochemicalReaction10116`, “RBBP7 binds histone H3.”
- The destination has **zero direct intervention seed**. Its propagated state is **+0.009796433**. Cutting the specific witnessed edge changes that state to **zero**.

This proves the implementation follows that stored directional dependency. It does not independently validate the biological mechanism or establish that its magnitude predicts expression. The exact witness and measured edge-cut result are in [comparison.json](../../../../archive/reports/direct_mil_gap/regulatory_priors/directed_activity_v1/comparison.json).

## Coverage and controls

Structural coverage reaches **1,281/1,703 FIT, 73/82 TUNE and 230/272 HOLD** perturbations. Under the same compiled states/readout, direct seeds alone cover 1,269/73/229. Therefore directed propagation itself adds 12 FIT and one HOLD supported routes; the larger coverage improvement relative to older encoders also reflects changed support/grouping and must not be attributed entirely to propagation.

The partial topology control rewires **7,900/27,737 edges (28.5%)** using degree-preserving swaps among supported readout states. It preserves relation-specific in/out degrees, total incoming mass, intervention coverage and the entity-class/location stratum assigned from each edge's first archived witness. Additional witnesses remain archived. Of 15,120 eligible edges, 52.2% change. Edges outside those eligibility conditions are retained; weighted outgoing mass and every detailed biological property are not preserved. This is a deliberately partial control, so it cannot test removal of all biological structure.

The direct-only arm uses the same state definitions and full-width readout with propagation disabled during training. It differs from the earlier rank-64 encoder; it isolates propagation within this new implementation. All four arms start from the same saved heterogeneous model and Adam state, use the same four minibatches, donor hiding and augmentation RNG, and optimize FIT only. Process parameters have identical initial values across the three added-input arms. No TUNE/HOLD selection occurs. HOLD remains development evidence.

Before the Actions run, a direct exploratory attempt stopped at calibration: MIOS and WDR24 had cancelling activating/inhibiting seed roles in the direct-only mode. The correction preserves those annotations, records the cancellations, and calibrates over numerically active FIT inputs. Propagation supplies a nonzero input for both in the directed and rewired arms. The earlier direct attempt is not the authoritative experiment; the complete measurement below comes from Actions.

## Measured results

The FIT monitor is the same 128 leave-one-out queries, not all FIT perturbations. Each update also includes the inherited full-FIT reconstruction term. Checkpoint disabling retains learned weights and the stored calibration without retraining.

| Arm or checkpoint intervention | FIT monitor PD | TUNE PD | HOLD PD |
| --- | ---: | ---: | ---: |
| Original heterogeneous checkpoint | 0.422284306 | 0.662507763 | 0.618852720 |
| Continued heterogeneous, four updates | 0.422898397 | 0.662548413 | 0.618716322 |
| Direct process input, four updates | 0.423843242 | 0.662423051 | 0.618655652 |
| Direct checkpoint, process input disabled | 0.422892789 | 0.662549838 | 0.618719694 |
| Real directed activity, four updates | 0.423850136 | 0.662466486 | 0.618672466 |
| Directed checkpoint, propagation disabled | 0.423837218 | 0.662480479 | 0.618683640 |
| Directed checkpoint, all process input disabled | 0.422892474 | 0.662550660 | 0.618719482 |
| Partially rewired activity, four updates | 0.423854873 | 0.662487756 | 0.618693743 |
| Rewired checkpoint, propagation disabled | 0.423843753 | 0.662494876 | 0.618701090 |
| Rewired checkpoint, all process input disabled | 0.422892280 | 0.662549884 | 0.618718913 |

Real topology is **0.000021270 lower on TUNE and 0.000021277 lower on HOLD** than rewired topology. Initial real-minus-rewired differences were +0.000000568 and −0.000002665, so initialization does not explain away the final direction of this short result. Real activity is also below continued hetero by 0.000081928 TUNE and 0.000043856 HOLD. Every continued arm is below the original checkpoint's HOLD score. There is no basis to replace that checkpoint.

The checkpoint interventions distinguish two effects. Disabling propagation improves HOLD by **0.000011174**. Disabling the complete process input improves it by **0.000047016**. Much of the measured harm therefore remains in the direct process-to-prediction behavior when propagation is removed. These conditional interventions do not supply a unique additive attribution, but they focus the next diagnostic on how the process readout learns, rather than treating topology as the sole cause.

## Optimization evidence and interpretation

Maximum total gradient norm is **0.214296**, below the clipping threshold of five. The first real-arm relation-coupling gradient norm is 0.000028316 and propagation-logit gradient magnitude is 0.000001799. Both receive actual Adam updates. Turning off propagation changes HOLD predictions by RMS **0.000049319**, so its evaluated-readout contribution is measurable. Turning off the full process input changes them by RMS **0.000798345**.

The readout learns much faster in relative parameter terms than the shared couplings: its first update moves a unit-Frobenius parameter matrix by **0.217302**, and subsequent update norms are 0.172225, 0.143319 and 0.123072. Relation coefficients remain close to their starting values after four steps. The readout has approximately 763,000 parameters; the four-update experiment does not establish that this capacity is appropriate for FIT.

The first-step signed pressure on output gain (`−dL/dgain_logit`) is +0.000019599 from teacher alignment, −0.000003932 from evaluated gene-Pearson, −0.000002550 from reconstruction and −0.000000509 from coefficient loss. In this parameterization, alignment favors increasing the overall contribution while the prediction terms favor decreasing it. Alignment favors decreasing propagation strength at that same point. This is local pressure on specified scalars, not an attribution of the entire readout update to distillation. It differs from the previous encoder's initial gain diagnostic, illustrating the dependence on representation and initialization.

The maximum output-gain fraction changes only from 0.040000 to 0.040025; activity and message bounds remain enforced. The observed FIT improvement with TUNE/HOLD deterioration therefore deserves investigation at the learned readout and objective, even with bounded scale. A concrete hypothesis is that the flexible readout learns FIT-specific directions much faster than the shared mechanism parameters. Establishing that requires signed per-loss gradients on the readout and a matched check of its update scale; four steps do not prove the hypothesis.

## Remaining scope and receipts

Generic human mechanisms still require further K562 context validation. The model uses two propagation steps and relation-shared couplings, with no measured activity supervision, individualized edge kinetics or full flux/stoichiometric simulation. GO-CAM, K562 eCLIP, curated stress bridges, Complex Portal recovery and typed Metabo acquisition remain pending additions. No external perturbation-response profiles were imported here. The prior information-setting and inherited DepMap audits remain as recorded in the source specification; current Family64 remains Joung-free.

The next diagnostic should measure which losses drive the grouped-state readout and whether its update size explains the early FIT/generalization tradeoff. The present result does not justify another topology expansion or a long training sweep by itself.

- [GitHub execution and checkpoint receipt](../../../../archive/reports/direct_mil_gap/regulatory_priors/directed_activity_v1/github_receipt.json): verified run/job URLs, code revision, artifact digest and all four checkpoint hashes.
- [Full measurements](../../../../archive/reports/direct_mil_gap/regulatory_priors/directed_activity_v1/comparison.json), [score contrasts](../../../../archive/reports/direct_mil_gap/regulatory_priors/directed_activity_v1/score_contrasts.json), [run log](../../../../archive/reports/direct_mil_gap/regulatory_priors/directed_activity_v1/run.log) and [per-perturbation scores](../../../../archive/reports/direct_mil_gap/regulatory_priors/directed_activity_v1/per_perturbation_scores.npz).
- [Graph receipt](../../../../archive/reports/direct_mil_gap/regulatory_priors/directed_activity_v1/graph_receipt.json), [edge witnesses](../../../../archive/reports/direct_mil_gap/regulatory_priors/directed_activity_v1/edge_witnesses.jsonl.gz) and [state sharing](../../../../archive/reports/direct_mil_gap/regulatory_priors/directed_activity_v1/state_groups.jsonl.gz).
- [Actions artifact, including model and optimizer states](https://github.com/pvd232/rico-rebuild/actions/runs/36704446025/artifacts/11091885173).

The authoritative Actions output directory is `/home/machina/rico-controlstate-stopping-experiment/direct_mil_directed_activity/36704446025-1`. Execution uses the existing `direct-mil-regulatory-graph.yml` dispatch with `study=directed_activity`, which calls `direct-mil-directed-activity.yml`. All executed source hashes were checked against the published checkout before adding this results report.
