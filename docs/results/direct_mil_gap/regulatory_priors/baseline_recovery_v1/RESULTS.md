# Recovering the historical 0.618853 HOLD baseline

**The complete AG/activity model has not recovered the historical baseline.** Three capped Actions probes separate the starting AG-route harm from continuation overfit. Resetting Adam worsens the result; directly optimizing clean deployed expression also improves FIT while worsening TUNE/HOLD. More continuation of this parent is not the supported recovery path.

The historical baseline is reproducible: **TUNE 0.662507765 / HOLD 0.618852720** in the resident implementation, with maximum prediction error below 7.2e-7 against the archived predictions. The model and evaluation assets have not lost the ability to produce the reference result. The checkpoint audit took **28.53 seconds** on the Actions L4 runner.

[Checkpoint audit run](https://github.com/pvd232/rico-rebuild/actions/runs/36755547115) · [complete audit](../../../../../archive/reports/direct_mil_gap/regulatory_priors/baseline_recovery_v1/audit.json) · [all run, artifact and checkpoint receipts](../../../../../archive/reports/direct_mil_gap/regulatory_priors/baseline_recovery_v1/github_receipt.json) · [machine-readable comparisons](../../../../../archive/reports/direct_mil_gap/regulatory_priors/baseline_recovery_v1/comparison.json)

## Where the score goes

The starting checkpoint for the recent activity experiments is the separately trained regulatory model, not the successful heterogeneous checkpoint. Its original HOLD is 0.618187951. Bounding its two evidence maps improves HOLD to 0.618682071, but leaves a deficit of 0.000170649 against the historical reference. Four continuation updates then reduce the mechanism-disabled control to 0.618473075. These are two distinct losses: the starting AG model and its subsequent continuation.

| Fixed checkpoint intervention | FIT monitor | TUNE | HOLD |
|---|---:|---:|---:|
| Historical baseline, replayed inside expanded architecture with regulatory relations off | 0.422284308 | 0.662507765 | 0.618852720 |
| Original reviewed AG parent | 0.423122416 | 0.662339772 | 0.618187951 |
| AG parent, evidence maps bounded | 0.422651979 | 0.661985083 | 0.618682071 |
| Same bounded parent, regulatory relations disabled | 0.422055700 | 0.661988561 | 0.618871704 |
| Four-update control, inherited linear decoder | 0.422680607 | 0.661888703 | 0.618473032 |
| Same control, actual shared decoder | 0.422680110 | 0.661888391 | 0.618473075 |
| Historical shared weights with trained bounded AG routes retained | 0.422709207 | 0.662470517 | 0.618647480 |
| Same transplant with learned signed activity and shared decoder | 0.422729576 | 0.662478020 | 0.618639103 |

Disabling the old regulatory relations recovers 0.000189633 HOLD at the bounded parent and slightly exceeds the historical HOLD reference. It loses 0.000596279 on the fixed FIT monitor; TUNE is essentially unchanged. This is a diagnostic of harmful generalization in the old message route, not an acceptable declaration that the complete AG/mechanistic model has recovered. It also does not establish that the underlying AG measurements lack useful information.

Replacing only the shared decoder with the inherited linear readout changes HOLD by less than 5e-8 at the continued control. The new readout is therefore not the explanation for this control's lost 0.000209 HOLD. Restoring the historical shared weights while keeping the trained AG route yields 0.618647480, so wholesale backbone transplantation does not solve the deficit either.

The transplant copies every same-shaped inherited tensor, copies the original eight rows of each expanded relation gate, and preserves AG's eta=1 and its new parameters. Missing names or unexpected shapes fail explicitly. With new relations disabled, its predictions match the historical archive. Thus this comparison is checked at the prediction level, rather than relying on permissive checkpoint loading.

## Which continuation updates hurt?

Each row below reverts one parameter block to the bounded parent, retaining all other four-update control parameters and the inherited readout. Expanded relation gates are partitioned by their original eight versus new four rows.

| One block reverted | TUNE | HOLD | HOLD recovered versus continued control |
|---|---:|---:|---:|
| Student | 0.661889441 | 0.618541500 | +0.000068467 |
| Established graph | 0.661958651 | 0.618545342 | +0.000072309 |
| AG-specific parameters | 0.661912339 | 0.618540424 | +0.000067392 |
| Retrieval scorer | 0.661895951 | 0.618477339 | +0.000004307 |

The damage is distributed across the student, established graph and AG parameters. These interventions are not additive and are not a causal variance decomposition. They identify where the actual updates express the regression; they do not, by themselves, distinguish optimizer momentum from current loss pressure.

The saved baseline and AG optimizers both record **learning rate 0.0003 and step 224** for the backbone. The continuation uses that same rate. An initial suspicion that continuation restarted a checkpoint saved at 0.0001 was wrong; the checkpoint inspection rules it out.

## Does resetting Adam recover the score?

No. A second Actions probe completed four joint updates per arm in **73.95 seconds**. It clears the inherited optimizer moments and step counters while preserving weights, learning rates, groups, full objective, initialization and training streams. The signed activity architecture, original AG graph and process graph all remain present. This is directly comparable to the [previous inherited-Adam check](../signed_activity_v1/RESULTS.md).

[Fresh-Adam run](https://github.com/pvd232/rico-rebuild/actions/runs/36755832631) · [complete results](../../../../../archive/reports/direct_mil_gap/regulatory_priors/baseline_recovery_v1/fresh_adam.json)

| Optimizer / activity | FIT monitor | TUNE | HOLD |
|---|---:|---:|---:|
| Inherited Adam / disabled activity | 0.422680110 | 0.661888391 | 0.618473075 |
| Fresh Adam / disabled activity | 0.422601025 | 0.661598720 | 0.618367288 |
| Inherited Adam / real activity | 0.422700984 | 0.661897532 | 0.618464883 |
| Fresh Adam / real activity | 0.422621974 | 0.661608177 | 0.618358731 |
| Inherited Adam / shuffled activity | 0.422658307 | 0.661845879 | 0.618451888 |
| Fresh Adam / shuffled activity | 0.422579565 | 0.661556142 | 0.618346079 |

Resetting Adam loses a further **0.000106152 HOLD** in the real arm. Correct activity still beats shuffled activity by 0.000012652 HOLD but loses 0.000008557 against its disabled control. Thus optimizer carry-over is not a sufficient explanation, and clearing it is not a recovery fix at these rates and conditions.

The first real minibatch additionally compares fresh and inherited Adam using exactly the same gradients, then restores the real training trajectory. The gradients are dotted with each actual update after the usual constraints. Both updates locally reduce every weighted training term. The predicted gene-loss changes are -0.001167256 fresh versus -0.000292196 inherited; alignment changes are -0.028196365 versus -0.006443978. Fresh Adam makes a larger first update (norm 0.296702 versus 0.196760) and larger first-order loss decreases, yet its endpoint scores are worse.

These loss-unit comparisons do not prove that alignment alone causes the regression: objective terms, augmented training inputs and withheld-donor conditions differ from deployed prediction. The direct next test changes to the deployed expression objective rather than inferring causation from gradient norms.

## Does the deployed expression objective recover the score?

No. The final probe took **40.04 seconds**, again four updates per arm. It retains the full AG graph, process/activity graph, signed decoder, joint parameter learning, fresh Adam, rates and query order. Its objective is 0.2 times the unweighted mean gene-Pearson error under the deployed temperature, response gain and control shift. It uses clean identity inputs and ordinary self-donor exclusion, with no random donor hiding, teacher alignment, coefficient loss, reconstruction loss or metric penalty. This is a finishing-regime test: several training conditions change together, so it cannot identify the individual effect of removing alignment.

[Deployed-objective run](https://github.com/pvd232/rico-rebuild/actions/runs/36756257731) · [complete results](../../../../../archive/reports/direct_mil_gap/regulatory_priors/baseline_recovery_v1/clean_prediction.json)

| Clean prediction finishing | FIT monitor | TUNE | HOLD |
|---|---:|---:|---:|
| Real activity, before | 0.422654316 | 0.661987493 | 0.618682030 |
| Activity-disabled control, after | 0.423666144 | 0.661206181 | 0.618125050 |
| Real activity, after | 0.423691380 | 0.661195232 | 0.618119943 |
| Shuffled activity, after | 0.423607394 | 0.661154445 | 0.618087278 |
| Real checkpoint, activity disabled | 0.423666124 | 0.661207919 | 0.618124711 |

The real arm gains **0.001037064 FIT**, loses **0.000792261 TUNE** and loses **0.000562087 HOLD**. Its old AG backbone, activity graph and shared decoder all update (parameter-change norms 0.526153, 0.137842 and 0.339259). Activity influence reaches 0.595% of FIT reference response RMS. Correct targets beat shuffled targets on both held-out splits but remain slightly worse than the disabled control. The large regression therefore does not require an active teacher loss during continuation, and is not explained by a silent activity branch.

Removing teacher alignment here does not undo the parent's historical training with alignment, nor prove that alignment never contributes to harm. It establishes the narrower result that continuation can overfit badly even when directly optimizing the evaluated expression objective. The fixed FIT monitor is an in-FIT diagnostic, not an independent validation set. The test covers four minibatches, not a converged finishing procedure.

## Recovery decision

Follow-up: [the learned calibrated mechanism is explicitly preserved in the verified baseline warm start](../preserved_mechanism_v1/RESULTS.md). The positive real-versus-shuffled signal is retained; the older AG response-message path is investigated separately.

Keep **0.618852720** as the verified reference and reject these continuation checkpoints as recovery candidates. No full training run was launched. Do not count the regulatory-off diagnostic (0.618871704) as successful integration: it removes the component under investigation and does not recover the reference TUNE score.

The next architecture should start from the verified successful heterogeneous checkpoint, preserve a near-identical prediction at integration, and learn new bounded activity effects jointly. The failed transplant shows that this requires changing how the added route is initialized and integrated, not copying an already harmful trained AG branch onto the baseline. AG topology and assay evidence should remain available, with their contribution measured in prediction units on FIT; the old static-evidence-to-response value path needs an explicit replacement or controlled reparameterization. A small learning rate alone would only slow the observed regression and would not establish useful biology.

Before another full run, require a fixed short joint comparison to retain baseline-level TUNE/HOLD and real evidence to improve on a coverage/scale-matched null. Those remain development checks; a publishable gain needs independent confirmation. These probes do not establish which new architecture will satisfy them.

## Scope

All reported comparisons use the same seed, calibrated readout, 82 TUNE identities and 272 HOLD identities. FIT scores use a fixed 128-query donor-excluded monitor. Raw prediction arrays and model binaries are confined to Actions artifacts. Canonical mappings, graph assets, Joung-free Family64 and external-response split policy remain unchanged. HOLD remains development evidence after repeated inspection.
