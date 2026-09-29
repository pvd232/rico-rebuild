# GenePT-conditioned neighbor weighting

Three matched arms, freshly trained from measured FIT responses. Teacher15 is frozen during student training; student32 is primary and16 diagnostic. The neighbor arm removes the old graph text projection and uses root GenePT64 to score candidate PPI112 descriptors. Spectral-PPI topology, four-neighbor support, two hops, response values, observed clamps, losses, and training schedules remain fixed.

| Model | Mean HOLD | Change vs original | Change vs no text | Mean TUNE | Wins vs original | Worst HOLD |
|---|---:|---:|---:|---:|---:|---:|
| Original graph GenePT | 0.579263033 | +0.000000000 | +0.000859074 | 0.349140678 | 0/4 | 0.578960131 |
| No GenePT | 0.578403959 | -0.000859074 | +0.000000000 | 0.349387499 | 0/4 | 0.578008708 |
| GenePT-conditioned neighbor weights | 0.578380759 | -0.000882275 | -0.000023200 | 0.349388114 | 0/4 | 0.578003587 |

| Model | Teacher | Student | HOLD | Change vs original | Change vs no text | TUNE |
|---|---:|---:|---:|---:|---:|---:|
| reference | 123460 | 123460 | 0.579472950 | +0.000000000 | +0.000849958 | 0.348920602 |
| reference | 123460 | 123461 | 0.579555326 | +0.000000000 | +0.000762455 | 0.350082984 |
| reference | 123461 | 123460 | 0.579063726 | +0.000000000 | +0.000872462 | 0.347799010 |
| reference | 123461 | 123461 | 0.578960131 | +0.000000000 | +0.000951423 | 0.349760114 |
| no_text | 123460 | 123460 | 0.578622992 | -0.000849958 | +0.000000000 | 0.349051952 |
| no_text | 123460 | 123461 | 0.578792872 | -0.000762455 | +0.000000000 | 0.350195336 |
| no_text | 123461 | 123460 | 0.578191264 | -0.000872462 | +0.000000000 | 0.348226991 |
| no_text | 123461 | 123461 | 0.578008708 | -0.000951423 | +0.000000000 | 0.350075717 |
| neighbor | 123460 | 123460 | 0.578591269 | -0.000881681 | -0.000031723 | 0.349062896 |
| neighbor | 123460 | 123461 | 0.578770077 | -0.000785249 | -0.000022794 | 0.350192719 |
| neighbor | 123461 | 123460 | 0.578158101 | -0.000905625 | -0.000033162 | 0.348232928 |
| neighbor | 123461 | 123461 | 0.578003587 | -0.000956544 | -0.000005121 | 0.350063915 |

## Did the scorer use gene-specific text?

Evaluation-only interventions hold model weights, donor memory, graph structure, candidate features, and response states fixed. Zero or cyclically shift only root GenePT text within each split. These are separately scored predictions, not an ensemble. They are not used to select checkpoints.

| Split | Correct text | Zero text | Shuffled text | Correct minus shuffled | Correct beats shuffled |
|---|---:|---:|---:|---:|---:|
| tune | 0.349388114 | 0.349387254 | 0.349387737 | +0.000000377 | 2/4 |
| hold | 0.578380759 | 0.578374281 | 0.578381458 | -0.000000699 | 0/4 |

A conditioned architecture can also learn preferences independent of text. These interventions measure its reliance on text after training; they do not replace a separately retrained structural-only scorer or establish causal biological interpretation.

| Epoch | Root KL from PPI | Root effective neighbors | Root weight MAE after text shuffle | Child KL from PPI | Query-text response gradient | Query-text alignment gradient | Query-text reconstruction gradient |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 3.99845 | 0 | 0 | 0 | 0 | 0 |
| 16 | 0.0007528068 | 3.995205 | 0.0009196457 | 0.0007480759 | 2.597299e-06 | 1.962962e-05 | 1.366572e-07 |
| 32 | 0.001315431 | 3.992928 | 0.001160223 | 0.001287986 | 3.82665e-06 | 3.233624e-05 | 1.717124e-07 |

## Learning losses

Full-FIT alignment and reconstruction magnitudes, averaged over matched pairs. Alignment weight remains1; reconstruction weight remains0.1. Every-epoch raw and weighted losses and scorer gradients are archived.

| Model | Epoch | Alignment | Weighted reconstruction | Weighted retrieval correlation | Retrieval coefficient MSE |
|---|---:|---:|---:|---:|---:|
| reference | 0 | 0.9966514 | 0.09401829 | 0.08595672 | 0.02599876 |
| reference | 16 | 0.2323955 | 0.08998339 | 0.06526066 | 0.01727574 |
| reference | 32 | 0.2035621 | 0.0894487 | 0.06397008 | 0.01693315 |
| no_text | 0 | 0.9966514 | 0.09401829 | 0.08595672 | 0.02599876 |
| no_text | 16 | 0.2352559 | 0.09001869 | 0.06551944 | 0.01731637 |
| no_text | 32 | 0.2065005 | 0.08949029 | 0.06422192 | 0.01697326 |
| neighbor | 0 | 0.9966514 | 0.09401829 | 0.08595672 | 0.02599876 |
| neighbor | 16 | 0.2352107 | 0.09001796 | 0.0655166 | 0.01731615 |
| neighbor | 32 | 0.2064425 | 0.08948944 | 0.06421774 | 0.01697291 |

Epoch16 diagnostic HOLD means: reference=0.578809230, no_text=0.578011993, neighbor=0.578000586. No retrospective endpoint change.

Predeclared confirmation gate: mean HOLD gain at least0.0002, at least3/4 matched wins, and worst HOLD no more than0.0001 below reference. Passed: False.

The screen does not justify replacing the frozen graph GenePT path. No additional confirmation run is required by the predeclared protocol.

Executed source `345a4435025074c506f65c665f1abb4ee3a69208`. [GitHub run](https://github.com/pvd232/rico-rebuild/actions/runs/36504316683). Cloud revision `38eb91ffb3bd43a44cc7b4351bd4ce260a5fc90adfbc0e0ed1b5147ad2838d3d`. All 36 saved checkpoints replayed in a fresh process with maximum error 0.0; all 235 cloud files hash verified.

- [Exact receipts](genept_neighbor_20260928/receipt.json), [paired endpoints](genept_neighbor_20260928/paired_primary_endpoints.csv), [decision](genept_neighbor_20260928/decision.json).
- [All loss and gradient trajectories](genept_neighbor_20260928/student_loss_and_gradient_trajectories.csv), [teacher losses](genept_neighbor_20260928/teacher_loss_trajectories.csv).
- [Routing diagnostics](genept_neighbor_20260928/routing_endpoints.csv), [text counterfactuals](genept_neighbor_20260928/text_counterfactuals.csv), [preflight](genept_neighbor_20260928/preflight.json).
- [Protocol](direct_mil_genept_neighbor_protocol_2026-09-28.md), [self-review](direct_mil_genept_neighbor_review_2026-09-28.md).

HOLD is adaptive development data. This is an AdaPert-inspired adaptation, not author code or a faithful AdaPert reproduction. No frozen pointer changed.
